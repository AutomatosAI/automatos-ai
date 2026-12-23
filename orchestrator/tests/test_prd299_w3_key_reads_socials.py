"""PRD-299 US-301 (socials): a server key holding socials:read reads its workspace's Socials over MCP.

A post records people: created_by and approved_by hold a member's sign-in id or email, and each history
(review_log) entry names its maker and may carry that maker's comment. A key has no person
(modules/tools/discovery/social_post_key_view.py). Through POST /api/v1/mcp:

- platform_get_social_post gives no created_by and no approved_by. An entry a key made is whole; an
  entry an agent made gives its agent's name and its comment only to a key that also holds agents:read,
  and keeps the rest (its maker's id, what it asks the owner); an entry that ends a render in failure
  gives what was decided, when and, for an agent's or a key's, by whom, never the stored text; every
  other entry, a person's or a platform job's, gives what was decided and when, never who and never the
  comment, and the post's render state and what it needs are read from that history;
- every stored failure's text on a post (a channel target's, the preview's, an AI-options slot's) is one
  fixed sentence to a key;
- platform_list_social_posts' rows are read from the same history, so a reviewer's words are not in
  what a post needs;
- platform_get_social_history and platform_get_social_plan are read as they are: neither answers a
  person's id, email or words; platform_get_social_plan_slots reads a made slot's why from the history a
  key reads, so a failed render's or a person's words are not in a key's slot lines;
- another workspace's posts and plans are never listed or read by id;
- a key without socials:read is listed none of the five and is refused each;
- in a workspace with Socials off the five are not listed, and each is refused in the Socials tools' own
  words;
- a member's read of a post, of the list and of the slot lines is as before, people and comments included.

The Socials switches are the real ones; only the platform's master switch (a system setting) is stood in
for, as tests/test_prd251w3_calendar.py does. The pattern is tests/test_prd299_w1_key_reads_tasks.py:
the route, real keys, real handlers, the real database.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.socials.settings import SOCIALS_OFF_FOR_WORKSPACE
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

SOCIALS = ("mcp:connect", "socials:read")
SOCIALS_AND_AGENTS = ("mcp:connect", "socials:read", "agents:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_HERE = ("platform_get_social_history", "platform_get_social_plan", "platform_get_social_plan_slots",
                "platform_get_social_post", "platform_list_social_posts")
TABLES = ("tool_execution_logs", "social_topics", "social_posts", "social_campaigns", "sdk_api_keys")
SOCIALS_ON = {"socials": {"enabled": True}}
SOCIALS_OFF = {"socials": {"enabled": False}}

PERSON = "user_reviewer01"
PERSON_EMAIL = "reviewer@example.com"
REVIEWER_NOTE = "The price on slide two is wrong: check it with me first."
APPROVAL_NOTE = "Approved after the call with the roastery."
RENDER_WHY = "The renderer refused the render: the brand font is missing."
PLAN, THEIR_PLAN = "Launch month", "Elsewhere plan"
LAUNCH, APPROVED, FAILED, THEIRS = "Launch week", "Spring roast", "Autumn reel", "Elsewhere launch"
NEVER_TO_A_KEY = (PERSON, PERSON_EMAIL, REVIEWER_NOTE, APPROVAL_NOTE, RENDER_WHY)

AGENT_DRAFT = {"at": "2026-12-01T09:00:00+00:00", "by": "agent:7", "action": "draft",
               "comment": "Drafted by Social Media Director.", "agent": "Social Media Director"}
KEY_SUBMIT = {"at": "2026-12-01T09:05:00+00:00", "by": "sdk:00000000-0000-4000-8000-000000000299",
              "action": "submit", "comment": "Sent for review from the shop's backend."}
JOB_SLOT = {"at": "2026-12-02T09:00:00+00:00", "by": "scheduler", "action": "slot_passed",
            "comment": "The slot passed before anyone approved it.", "planned_for": "2026-12-02T09:00:00+00:00"}
PERSON_ASKS = {"at": "2026-12-02T10:00:00+00:00", "by": PERSON, "action": "request_changes", "comment": REVIEWER_NOTE}
PERSON_MOVES = {"at": "2026-12-02T10:05:00+00:00", "by": PERSON_EMAIL, "action": "reslot", "comment": None,
                "planned_for": "2026-12-09T09:00:00+00:00"}
LAUNCH_LOG = [AGENT_DRAFT, KEY_SUBMIT, JOB_SLOT, PERSON_ASKS, PERSON_MOVES]
AGENT_NAME = AGENT_DRAFT["agent"]
AGENT_DRAFT_AS_A_KEY_READS = {"at": AGENT_DRAFT["at"], "by": "agent:7", "action": "draft"}  # no agents:read
LAUNCH_AS_A_KEY_READS = [
    AGENT_DRAFT_AS_A_KEY_READS, KEY_SUBMIT,
    {"at": JOB_SLOT["at"], "action": "slot_passed", "planned_for": JOB_SLOT["planned_for"]},
    {"at": PERSON_ASKS["at"], "action": "request_changes"},
    {"at": PERSON_MOVES["at"], "action": "reslot", "planned_for": PERSON_MOVES["planned_for"]},
]
PERSON_APPROVES = {"at": "2026-12-03T09:00:00+00:00", "by": PERSON_EMAIL, "action": "approve", "comment": APPROVAL_NOTE}
RENDER_STARTED = {"at": "2026-12-04T09:00:00+00:00", "by": PERSON, "action": "render", "comment": None,
                  "gives_up_at": "2026-12-04T09:25:00+00:00"}
RENDER_FAILED = {"at": "2026-12-04T09:10:00+00:00", "by": PERSON, "action": "render_failed", "comment": RENDER_WHY}
APPROVED_AT = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
CHANGES_ASKED = "the changes a reviewer asked for"

# Posts only some tests seed: an agent's render that failed with a stored reason, an agent's ask for input,
# and a person's ask for input on a plan's post.
REEL, ASKS, SLOT_FAILED, SLOT_WAITS = "Winter reel", "Price card", "Plan reel", "Plan price card"
AGENT_RENDER_WHY = "media-render answered 502 from render-1.example.invalid for job 77"
FOOTAGE_WHY = "The generation service refused account 42 at https://gen.example.invalid/v1/images"
AGENT_RENDER = {"at": "2026-12-06T09:00:00+00:00", "by": "agent:7", "action": "render", "comment": None,
                "gives_up_at": "2026-12-06T09:25:00+00:00"}
AGENT_RENDER_FAILED = {"at": "2026-12-06T09:12:00+00:00", "by": "agent:7", "action": "render_failed",
                       "comment": AGENT_RENDER_WHY, "report": {"errors": [{"message": AGENT_RENDER_WHY}]}}
AGENT_ASKS = {"at": "2026-12-06T10:00:00+00:00", "by": "agent:7", "action": "needs_input",
              "comment": "Social Media Director could not find the launch price.", "fields": ["Big number"],
              "questions": ["What is the launch price?"], "warnings": ["The photo is dark."]}
AGENT_ASKS_AS_A_KEY_READS = {key: value for key, value in AGENT_ASKS.items() if key != "comment"}
PERSON_INPUT_NOTE = "Waiting on the roastery's confirmed price from the reviewer."
PERSON_INPUT = {"at": "2026-12-06T11:00:00+00:00", "by": PERSON, "action": "needs_input",
                "comment": PERSON_INPUT_NOTE, "fields": []}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _workspace(new_session, name, settings):
    ws = make_workspace(new_session, name)
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(settings), "w": ws})
    s.commit()
    s.close()
    return ws


def _post(s, ws, title, created_by, **fields):
    """A post made as the Socials service makes one, then given ``fields`` (its status, its history)."""
    from modules.socials import service

    post = service.create_draft(s, workspace_id=UUID(ws), created_by=created_by, title=title,
                                copy={"base": "Doors open on Friday."})
    for name, value in fields.items():
        setattr(post, name, value)
    s.flush()
    return str(post.id)


def _plan(s, ws, name):
    """An active plan that posts text to LinkedIn at 09:00 every day this week, made by a person."""
    from core.models.socials import SocialCampaign
    from modules.socials import campaigns, plans

    today = datetime.now(timezone.utc).date()
    cadence = plans.validate_cadence([{"channels": ["linkedin"], "format": "text", "days": list(plans.WEEKDAYS),
                                       "time": "09:00"}], {})
    plan = SocialCampaign(
        workspace_id=UUID(ws), created_by=PERSON, name=name, kind=plans.PLAN, status=plans.ACTIVE,
        approval_mode=campaigns.PER_POST, approved_hash_set=[], goal="Fill the launch week.",
        audience="Coffee drinkers in town.", starts_on=today, ends_on=today + timedelta(days=6), timezone="UTC",
        cadence=cadence, sources=plans.validate_sources(None), make=plans.validate_make(plans.NEW_PLAN_MAKE),
        research=plans.validate_research(None), late_policy=plans.SKIP, slot_overrides={},
    )
    s.add(plan)
    s.flush()
    return str(plan.id)


def _seed(new_session, ws, other):
    s = new_session()
    try:
        ids = {
            LAUNCH: _post(s, ws, LAUNCH, PERSON, status="changes_requested", review_log=LAUNCH_LOG),
            APPROVED: _post(s, ws, APPROVED, "agent:7", status="approved", approved_by=PERSON_EMAIL,
                            approved_at=APPROVED_AT, review_log=[AGENT_DRAFT, PERSON_APPROVES]),
            FAILED: _post(s, ws, FAILED, PERSON, status="failed", review_log=[RENDER_STARTED, RENDER_FAILED]),
            THEIRS: _post(s, other, THEIRS, PERSON, status="changes_requested", review_log=[PERSON_ASKS]),
            PLAN: _plan(s, ws, PLAN),
            THEIR_PLAN: _plan(s, other, THEIR_PLAN),
        }
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def socials(new_session, monkeypatch):
    import modules.socials.settings as socials_settings

    monkeypatch.setattr(socials_settings, "read_system_setting", lambda category, key: "true")
    ws = _workspace(new_session, "prd299-socials", SOCIALS_ON)
    other = _workspace(new_session, "prd299-socials-other", SOCIALS_ON)
    off = _workspace(new_session, "prd299-socials-off", SOCIALS_OFF)
    ids = _seed(new_session, ws, other)
    yield NS(ws=ws, other=other, off=off, ids=ids, new_session=new_session, client=route_client(monkeypatch),
             key=mint_server_key(new_session, ws, SOCIALS)["key"])
    for workspace in (ws, other, off):
        drop_workspace(new_session, workspace, TABLES)


def _call(socials, name, arguments=None, key=None):
    reply = call_tool(socials.client, key or socials.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _more_posts(socials, *posts):
    """Posts only this test needs, in the key's workspace, as (title, fields): {title: id}."""
    s = socials.new_session()
    try:
        ids = {title: _post(s, socials.ws, title, PERSON, **fields) for title, fields in posts}
        s.commit()
        return ids
    finally:
        s.close()


def _key_reading_agents(socials):
    return mint_server_key(socials.new_session, socials.ws, SOCIALS_AND_AGENTS)["key"]


def _shows_no_person(answer):
    shown = json.dumps(answer)
    return not any(words in shown for words in NEVER_TO_A_KEY)


def _member(socials, handler_name, params):
    """A member's read: the handler as the executor calls it, on no key's turn."""
    from modules.tools.discovery import handlers_socials

    s = socials.new_session()
    try:
        return asyncio.run(getattr(handlers_socials, handler_name)(s, UUID(socials.ws), params))
    finally:
        s.close()


def _read_view_of(socials, post_id):
    """``read_view`` of the stored post, as every turn but a server key's reads it."""
    from core.models.socials import SocialPost
    from modules.tools.discovery.social_post_results import read_view

    s = socials.new_session()
    try:
        return read_view(s.get(SocialPost, UUID(post_id)).to_dict())
    finally:
        s.close()


def _params():
    """Each read with what it requires, naming nothing of any workspace."""
    return {
        "platform_get_social_history": {}, "platform_get_social_plan": {"plan_id": str(uuid4())},
        "platform_get_social_plan_slots": {}, "platform_get_social_post": {"post_id": str(uuid4())},
        "platform_list_social_posts": {},
    }


def test_a_key_holding_socials_read_is_listed_every_socials_read(socials):
    listed = {tool["name"] for tool in list_tools(socials.client, socials.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed


def test_a_post_names_no_person_keeps_a_keys_entry_whole_and_an_agents_without_its_name(socials):
    post = _call(socials, "platform_get_social_post", {"post_id": socials.ids[LAUNCH]})["post"]
    assert "created_by" not in post and "approved_by" not in post
    assert (post["id"], post["title"], post["status"]) == (socials.ids[LAUNCH], LAUNCH, "changes_requested")
    assert post["review_log"] == LAUNCH_AS_A_KEY_READS and post["review_log_total"] == len(LAUNCH_LOG)
    assert any(need.startswith(CHANGES_ASKED) for need in post["needs"]) and _shows_no_person(post)


def test_an_approved_post_gives_when_it_was_approved_never_who_or_their_note(socials):
    post = _call(socials, "run_action", {"action": "platform_get_social_post",
                                         "params": {"post_id": socials.ids[APPROVED]}})["post"]
    assert "approved_by" not in post and "created_by" not in post
    assert post["status"] == "approved" and datetime.fromisoformat(post["approved_at"]) == APPROVED_AT
    assert post["review_log"] == [AGENT_DRAFT_AS_A_KEY_READS, {"at": PERSON_APPROVES["at"], "action": "approve"}]
    assert _shows_no_person(post)


def test_a_render_a_person_started_gives_its_times_never_the_words_its_entry_held(socials):
    post = _call(socials, "platform_get_social_post", {"post_id": socials.ids[FAILED]})["post"]
    assert post["render"] == {"state": "failed", "started_at": RENDER_STARTED["at"],
                              "gives_up_at": RENDER_STARTED["gives_up_at"], "finished_at": RENDER_FAILED["at"],
                              "why": None}
    assert _shows_no_person(post)


def test_a_channels_stored_failure_is_one_fixed_sentence_to_a_key():
    from modules.tools.discovery.social_post_key_view import PUBLISH_FAILED, post_as_a_key_reads

    stored = "HTTPError: 500 from https://channel.example.invalid/v2/posts"
    post = {"id": 7, "status": "failed", "review_log": [], "targets": [
        {"toolkit": "linkedin", "status": "failed", "error": stored},
        {"toolkit": "x", "status": "published", "error": None}]}
    seen = post_as_a_key_reads(post)
    assert [target["error"] for target in seen["targets"]] == [PUBLISH_FAILED, None]
    assert "example.invalid" not in str(seen)
    assert post["targets"][0]["error"] == stored  # the post itself is not changed


def test_an_agents_name_and_words_go_only_to_a_key_that_also_reads_agents(socials):
    ids = _more_posts(socials, (ASKS, {"status": "draft", "review_log": [AGENT_DRAFT, AGENT_ASKS]}))
    plain = _call(socials, "platform_get_social_post", {"post_id": ids[ASKS]})["post"]
    assert plain["review_log"] == [AGENT_DRAFT_AS_A_KEY_READS, AGENT_ASKS_AS_A_KEY_READS]
    assert plain["render"]["state"] == "waiting" and plain["render"]["why"] is None
    assert AGENT_NAME not in json.dumps(plain)
    agents = _key_reading_agents(socials)
    both = _call(socials, "platform_get_social_post", {"post_id": ids[ASKS]}, key=agents)["post"]
    assert both["review_log"] == [AGENT_DRAFT, AGENT_ASKS] and both["render"]["why"] == AGENT_ASKS["comment"]
    launch = _call(socials, "platform_get_social_post", {"post_id": socials.ids[LAUNCH]}, key=agents)["post"]
    assert launch["review_log"] == [AGENT_DRAFT, *LAUNCH_AS_A_KEY_READS[1:]] and _shows_no_person(launch)


def test_a_render_an_agent_started_and_failed_reads_failed_with_no_stored_text(socials):
    from modules.socials.ai_options import ERROR_KEY
    from modules.tools.discovery.social_post_key_view import OPTIONS_FAILED

    footage = {"hook": {"prompt": "Steam over a cup", "options": [], ERROR_KEY: FOOTAGE_WHY}}
    ids = _more_posts(socials, (REEL, {"status": "failed", "review_log": [AGENT_RENDER, AGENT_RENDER_FAILED],
                                       "footage": footage}))
    for key in (socials.key, _key_reading_agents(socials)):
        post = _call(socials, "platform_get_social_post", {"post_id": ids[REEL]}, key=key)["post"]
        assert post["render"] == {"state": "failed", "started_at": AGENT_RENDER["at"],
                                  "gives_up_at": AGENT_RENDER["gives_up_at"],
                                  "finished_at": AGENT_RENDER_FAILED["at"], "why": None}
        assert post["review_log"][-1] == {"at": AGENT_RENDER_FAILED["at"], "by": "agent:7", "action": "render_failed"}
        assert post["footage"]["hook"] == {**footage["hook"], ERROR_KEY: OPTIONS_FAILED}
        listed = _call(socials, "platform_list_social_posts", key=key)
        for shown in (json.dumps(post), json.dumps(listed)):
            assert AGENT_RENDER_WHY not in shown and FOOTAGE_WHY not in shown
    member = _member(socials, "get_social_post", {"post_id": ids[REEL]})["post"]
    assert member["render"]["why"] == AGENT_RENDER_WHY and member["footage"] == footage


def test_a_keys_own_entry_is_whole_and_a_failed_render_gives_what_when_and_who_only():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.social_post_key_view import entry_as_a_key_reads

    key_failed = {**AGENT_RENDER_FAILED, "by": KEY_SUBMIT["by"]}
    with turn_surface(SERVER_KEY, SOCIALS_AND_AGENTS, key="sdk:test"):
        assert entry_as_a_key_reads(KEY_SUBMIT) == KEY_SUBMIT
        assert entry_as_a_key_reads(key_failed) == {"at": key_failed["at"], "by": KEY_SUBMIT["by"],
                                                    "action": "render_failed"}
        assert entry_as_a_key_reads(RENDER_FAILED) == {"at": RENDER_FAILED["at"], "action": "render_failed"}


def test_every_stored_failure_on_a_post_and_its_kept_entries_is_a_fixed_sentence_to_a_key():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.socials import ai_options, service
    from modules.tools.discovery.social_post_key_view import (
        FAILURE_ACTIONS,
        OPTIONS_FAILED,
        PREVIEW_FAILED,
        PUBLISH_FAILED,
        post_as_a_key_reads,
    )

    assert set(FAILURE_ACTIONS) == {service.ACTION_RENDER_FAILED, service.ACTION_PUBLISH_FAILED}
    stored = "HTTPError: 502 from https://channel.example.invalid/v2/posts/77"
    outcome = [{"channel": "linkedin post", "status": "failed", "error": stored},
               {"channel": "x post", "status": "published", "error": None}]
    partly = {"at": "2026-12-07T09:00:00+00:00", "by": "agent:7", "action": service.ACTION_PARTIALLY_PUBLISHED,
              "comment": "Published to 1 of 2 channels; retry the others.", "targets": outcome}
    nothing = {"at": "2026-12-07T10:00:00+00:00", "by": KEY_SUBMIT["by"], "action": service.ACTION_PUBLISH_FAILED,
               "comment": f"Nothing was published: linkedin post: {stored}", "targets": outcome}
    post = {"id": 9, "status": "partially_published", "preview": {"status": "failed", "error": stored, "files": []},
            "footage": {"hook": {"prompt": "Steam", ai_options.ERROR_KEY: stored},
                        "broll": {"prompt": "Beans", "status": "done"}},
            "targets": [{"toolkit": "linkedin", "status": "failed", "error": stored}], "review_log": [partly, nothing]}
    with turn_surface(SERVER_KEY, SOCIALS_AND_AGENTS, key="sdk:test"):
        seen = post_as_a_key_reads(post)
    assert stored not in json.dumps(seen)
    assert seen["preview"] == {"status": "failed", "error": PREVIEW_FAILED, "files": []}
    assert seen["footage"] == {"hook": {"prompt": "Steam", ai_options.ERROR_KEY: OPTIONS_FAILED},
                               "broll": post["footage"]["broll"]}
    assert seen["targets"][0]["error"] == PUBLISH_FAILED
    assert seen["review_log"][0] == {**partly, "targets": [{**outcome[0], "error": PUBLISH_FAILED}, outcome[1]]}
    assert seen["review_log"][1] == {"at": nothing["at"], "by": KEY_SUBMIT["by"], "action": "publish_failed"}
    assert post["preview"]["error"] == stored and post["review_log"][0]["targets"][0]["error"] == stored


def test_a_members_read_of_a_post_is_as_before(socials):
    answer = _member(socials, "get_social_post", {"post_id": socials.ids[LAUNCH]})
    assert answer["post"] == _read_view_of(socials, socials.ids[LAUNCH])
    assert answer["post"]["created_by"] == PERSON and answer["post"]["review_log"] == LAUNCH_LOG
    approved = _member(socials, "get_social_post", {"post_id": socials.ids[APPROVED]})
    assert approved["post"]["approved_by"] == PERSON_EMAIL and approved["post"]["review_log"][-1] == PERSON_APPROVES
    failed = _member(socials, "get_social_post", {"post_id": socials.ids[FAILED]})
    assert failed["post"]["render"]["why"] == RENDER_WHY


def test_a_key_lists_its_workspaces_posts_and_no_persons_words(socials):
    listed = _call(socials, "platform_list_social_posts")
    rows = {row["title"]: row for row in listed["posts"]}
    assert set(rows) == {LAUNCH, APPROVED, FAILED} and listed["total"] == 3
    assert rows[LAUNCH]["id"] == socials.ids[LAUNCH]
    assert any(need.startswith(CHANGES_ASKED) for need in rows[LAUNCH]["needs"])
    assert _shows_no_person(listed) and THEIRS not in json.dumps(listed)
    asked = _call(socials, "run_action", {"action": "platform_list_social_posts",
                                          "params": {"status": ["changes_requested"]}})
    assert [row["title"] for row in asked["posts"]] == [LAUNCH] and _shows_no_person(asked)


def test_a_members_list_is_as_before(socials):
    answer = _member(socials, "list_social_posts", {})
    rows = {row["title"]: row for row in answer["posts"]}
    assert any(REVIEWER_NOTE in need for need in rows[LAUNCH]["needs"])
    assert any(RENDER_WHY in need for need in rows[FAILED]["needs"])


def test_a_key_reads_its_workspaces_history_as_it_is(socials):
    history = _call(socials, "platform_get_social_history")
    assert {post["title"] for post in history["posts"]} == {LAUNCH, APPROVED} and history["count"] == 2
    went_out = _call(socials, "run_action", {"action": "platform_get_social_history", "params": {"went_out": True}})
    assert went_out["posts"] == [] and _shows_no_person((history, went_out))
    assert THEIRS not in json.dumps((history, went_out))


def test_a_key_reads_its_workspaces_plan_as_it_is(socials):
    answer = _call(socials, "platform_get_social_plan", {"plan_id": socials.ids[PLAN]})
    assert set(answer["plan"]) == {"id", "name", "goal", "audience", "starts_on", "ends_on", "timezone", "cadence",
                                   "sources", "status"}
    assert (answer["plan"]["id"], answer["plan"]["name"], answer["bank"]) == (socials.ids[PLAN], PLAN, [])
    assert {post["title"] for post in answer["history"]} == {LAUNCH, APPROVED}
    assert _shows_no_person(answer) and THEIR_PLAN not in json.dumps(answer)


def test_a_key_reads_its_workspaces_plan_slots_as_they_are(socials):
    today = datetime.now(timezone.utc).date().isoformat()
    one = _call(socials, "platform_get_social_plan_slots", {"plan_id": socials.ids[PLAN], "from": today, "days": 1})
    every = _call(socials, "run_action", {"action": "platform_get_social_plan_slots", "params": {}})
    for answer in (one, every):
        assert any(f" | {PLAN} | r1 | " in line for line in answer["lines"]), answer
        assert THEIR_PLAN not in json.dumps(answer) and _shows_no_person(answer)


def test_a_keys_slot_lines_give_no_stored_why_and_a_members_still_do(socials):
    today = datetime.now(timezone.utc).date()
    plan = UUID(socials.ids[PLAN])
    _more_posts(socials,
                (SLOT_FAILED, {"status": "failed", "campaign_id": plan, "slot_key": f"r1|{today.isoformat()}|09:00",
                               "review_log": [AGENT_RENDER, AGENT_RENDER_FAILED]}),
                (SLOT_WAITS, {"status": "draft", "campaign_id": plan,
                              "slot_key": f"r1|{(today + timedelta(days=1)).isoformat()}|09:00",
                              "review_log": [PERSON_INPUT]}))
    params = {"plan_id": socials.ids[PLAN], "from": today.isoformat(), "days": 2}
    for key in (socials.key, _key_reading_agents(socials)):
        lines = _call(socials, "platform_get_social_plan_slots", params, key=key)["lines"]
        assert any(line.endswith(f" | {PLAN} | r1 | made (failed)") for line in lines), lines
        assert any(line.endswith(f" | {PLAN} | r1 | made (draft)") for line in lines), lines
        assert AGENT_RENDER_WHY not in json.dumps(lines) and PERSON_INPUT_NOTE not in json.dumps(lines)
    member = _member(socials, "get_social_plan_slots", params)["lines"]
    assert any(line.endswith(f"made (failed): its render failed: {AGENT_RENDER_WHY}") for line in member), member
    assert any(line.endswith(f"made (draft): it waits for you: {PERSON_INPUT_NOTE}") for line in member), member


def test_another_workspaces_post_and_plan_are_never_read_by_id(socials):
    for name, params in (("platform_get_social_post", {"post_id": socials.ids[THEIRS]}),
                         ("platform_get_social_plan", {"plan_id": socials.ids[THEIR_PLAN]}),
                         ("platform_get_social_plan_slots", {"plan_id": socials.ids[THEIR_PLAN]})):
        reply = call_tool(socials.client, socials.key, name, params)
        assert reply["isError"] is True, name
        assert THEIRS not in tool_text(reply) and THEIR_PLAN not in tool_text(reply), name


def test_a_key_without_socials_read_is_listed_none_and_refused_each(socials):
    board = mint_server_key(socials.new_session, socials.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(socials.client, board, list_all=True)}
    assert listed and listed.isdisjoint(OFFERED_HERE)
    for name, params in _params().items():
        by_name = call_tool(socials.client, board, name, params)
        via_run = call_tool(socials.client, board, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_with_socials_off_a_key_is_listed_none_and_refused_each(socials):
    key = mint_server_key(socials.new_session, socials.off, SOCIALS)["key"]
    listed = {tool["name"] for tool in list_tools(socials.client, key, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    for name, params in _params().items():
        by_name = call_tool(socials.client, key, name, params)
        via_run = call_tool(socials.client, key, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert reply["isError"] is True and SOCIALS_OFF_FOR_WORKSPACE in tool_text(reply), name
