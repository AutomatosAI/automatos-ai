"""PRD-299 Wave 4 (socials-a): a server key holding socials:write creates, changes, pauses, ends, deletes and
researches the workspace's Socials plans, and moves a planned slot, over MCP.

Through POST /api/v1/mcp, with real keys and the real handlers (handlers_social_plans.py), the key's rule
(social_plan_key_writes.py) and the cards (social_plan_cards.py):

- a create waits for a person on every call: one approval, whose card names the new plan, its dates, each cadence
  row with its own visual source, and how it makes its posts (rhythm, visual mix, daily cap), and no plan yet;
  approval_mode and a research switch are refused by name, an invalid plan is refused with the plan store's words,
  and nobody is asked;
- a change of the plan's name or notes runs on the call; a change of when or what it makes waits, its card saying
  each new value; the key's sources keep the plan's stored switches; an ended plan does not change; a null for a
  stored setting is refused by name and the plan keeps it; in a workspace that never had research, a change waits
  (its save would install the research Playbook) and nothing is installed;
- a pause runs on the call; a resume or an end waits; a move the plan cannot make is refused, nobody asked;
- a delete waits, its card naming the plan, its topics and its posts; another workspace's plan is not found;
- research waits; an ended plan is not researched; granted, the run is recorded as the key's, started with no mark;
  a run that cannot start reads as one fixed sentence; a step of a research run does not start another;
- a slot moves on the call; a slot whose post is made does not;
- granted, the handler records a key's plan as the key's; an agent's as the agent's.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.socials.plan_store import SLOT_POST_MADE
from modules.tools.discovery.social_plan_key_view import RESEARCH_NOT_STARTED
from modules.tools.discovery.social_plan_cards import SETS_UP_RESEARCH
from modules.tools.discovery.social_plan_key_writes import (
    ENDED,
    NO_APPROVAL_MODE,
    NO_NULL,
    NO_SWITCH,
    NOT_RESEARCHED,
    key_waits,
)
from modules.tools.discovery.social_plan_refs import PLAN_NOT_FOUND
from services.socials_research_setup import KEY_RESEARCH_INSTALLED_AT
from tests.helpers_prd299 import drop_workspace, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w4_socials import (
    GRANTS,
    PERSON,
    PLANS,
    TABLES,
    count,
    done,
    grant_reasons,
    plan_row,
    refused,
    run,
    seed_plan,
    seed_topic,
    socials_workspace,
    switch_on,
)

WRITE = ("mcp:connect", "socials:write")
READ_ONLY = ("mcp:connect", "socials:read")
CREATE, UPDATE = "platform_create_social_plan", "platform_update_social_plan"
STATUS, DELETE = "platform_set_social_plan_status", "platform_delete_social_plan"
RESEARCH, MOVE = "platform_run_social_plan_research", "platform_move_social_plan_slot"
PLAN, ENDED_PLAN, PAUSED_PLAN, THEIRS = "Opening month", "Last spring", "On hold", "Elsewhere plan"
NEW_PLAN = "Spring launch"
ROW = {"channels": ["linkedin"], "format": "text", "days": ["mon", "wed"], "time": "09:00"}
# A workspace that had research set up: a plan's save there installs nothing.
RESEARCH_SET_UP = {"socials": {"enabled": True, KEY_RESEARCH_INSTALLED_AT: "2026-12-01T06:00:00+00:00"}}
SETTINGS = ("sources", "make", "research", "cadence", "late_policy", "approval_mode")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, other):
    from modules.socials import plans

    s = new_session()
    try:
        plan = seed_plan(s, ws, PLAN, sources=plans.validate_sources({"github": True, "notes": "Roast dates."}))
        ids = {"plan": plan, "ended": seed_plan(s, ws, ENDED_PLAN, status=plans.ENDED),
               "paused": seed_plan(s, ws, PAUSED_PLAN, status=plans.PAUSED), "theirs": seed_plan(s, other, THEIRS),
               "topic": seed_topic(s, ws, plan, "Meet the roaster", PERSON)}
        seed_topic(s, ws, plan, "Why we rest our beans", PERSON)
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def desk(new_session, monkeypatch):
    from services import socials_research_setup

    switch_on(monkeypatch)
    monkeypatch.setattr(socials_research_setup, "after_plan_save", lambda db, ws, now: None)
    ws = socials_workspace(new_session, "prd299-w4-plan-writes", RESEARCH_SET_UP)
    other = socials_workspace(new_session, "prd299-w4-o")
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, ids=_seed(new_session, ws, other), key=key["key"], principal=f"sdk:{key['id']}",
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _new_plan(**over):
    today = datetime.now(timezone.utc).date()
    plan = {"name": NEW_PLAN, "starts_on": today.isoformat(), "ends_on": (today + timedelta(days=13)).isoformat(),
            "timezone": "UTC", "cadence": [dict(ROW)]}
    return {**plan, **over}


def _waits(desk, action, params):
    answer = done(desk.client, desk.key, action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    assert count(desk.new_session, GRANTS, desk.ws) == 1
    return grant_reasons(desk.new_session, desk.ws)[0]


def _refused(desk, action, params):
    said = refused(desk.client, desk.key, action, params)
    assert count(desk.new_session, GRANTS, desk.ws) == 0
    return said


def _as(desk, handler, params, *, key=True):
    """The handler run as a granted key's call runs it (``turn_surface``), or as an agent's (``key=False``)."""
    from contextlib import nullcontext

    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery import handlers_social_plans

    s = desk.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=desk.principal) if key else nullcontext():
            return asyncio.run(getattr(handlers_social_plans, handler)(s, UUID(desk.ws), params))
    finally:
        s.close()


# ── create ──────────────────────────────────────────────────────────────────

def test_a_keys_new_plan_waits_and_its_card_names_the_plan_and_its_rows(desk):
    plans = count(desk.new_session, PLANS, desk.ws)
    reason = _waits(desk, CREATE, _new_plan())
    assert f"'{NEW_PLAN}' (new Socials plan)" in reason and "posts text to linkedin on mon, wed at 09:00" in reason
    assert count(desk.new_session, PLANS, desk.ws) == plans


@pytest.mark.parametrize(("over", "said"), [
    ({"approval_mode": "series"}, NO_APPROVAL_MODE),
    ({"sources": {"github": True}}, NO_SWITCH.format(switch="github")),
], ids=["approval-mode", "research-switch"])
def test_what_a_person_chooses_is_refused_by_name_and_nobody_is_asked(desk, over, said):
    assert _refused(desk, CREATE, _new_plan(**over)) == said


def test_an_invalid_plan_is_refused_with_the_plan_stores_words_and_nobody_is_asked(desk):
    today = datetime.now(timezone.utc).date()
    said = _refused(desk, CREATE, _new_plan(ends_on=(today - timedelta(days=3)).isoformat()))
    assert "a plan ends on or after its start" in said


def test_a_keys_new_plans_card_says_each_rows_visual_source_and_the_visual_mix(desk):
    row = {**ROW, "format": "video", "visual": {"source": "ai_footage"}}
    reason = _waits(desk, CREATE, _new_plan(cadence=[row], make={"visual_mix": {"ai_footage": 100}, "max_per_day": 3}))
    assert "posts video to linkedin on mon, wed at 09:00, its visuals from ai_footage" in reason
    assert "makes its posts weekly, visuals from ai_footage 100%, at most 3 a day" in reason


def test_granted_a_keys_plan_is_recorded_as_the_keys_and_read_with_no_person(desk):
    answer = _as(desk, "create_social_plan", _new_plan(goal="Fill the spring."))
    assert answer["success"] is True, answer
    assert "created_by" not in answer["plan"] and answer["plan"]["name"] == NEW_PLAN
    row = plan_row(desk.new_session, answer["plan"]["id"])
    assert (row["created_by"], row["status"], row["goal"]) == (desk.principal, "active", "Fill the spring.")


def test_granted_the_rule_holds_again_and_nothing_is_made(desk):
    plans = count(desk.new_session, PLANS, desk.ws)
    assert _as(desk, "create_social_plan", _new_plan(approval_mode="series")) == {
        "success": False, "error": NO_APPROVAL_MODE}
    assert count(desk.new_session, PLANS, desk.ws) == plans


def test_an_agents_plan_is_recorded_as_the_agents(desk):
    answer = _as(desk, "create_social_plan", {**_new_plan(), "_agent_id": 7}, key=False)
    assert answer["success"] is True and answer["plan"]["created_by"] == "agent:7"


# ── update ──────────────────────────────────────────────────────────────────

def test_a_keys_change_of_name_and_notes_runs_and_keeps_the_stored_switches(desk):
    answer = done(desk.client, desk.key, UPDATE, {"plan_id": desk.ids["plan"], "name": "Opening weeks",
                                                  "sources": {"notes": "Say the roast date."}})
    assert answer["plan"]["name"] == "Opening weeks" and "created_by" not in answer["plan"]
    row = plan_row(desk.new_session, desk.ids["plan"])
    assert (row["name"], row["sources"]["notes"], row["sources"]["github"]) == (
        "Opening weeks", "Say the roast date.", True)
    assert count(desk.new_session, GRANTS, desk.ws) == 0


def test_a_keys_change_of_when_the_plan_makes_waits_and_changes_nothing(desk):
    reason = _waits(desk, UPDATE, {"plan_id": desk.ids["plan"], "cadence": [{**ROW, "time": "18:00"}]})
    assert f"'{PLAN}' (Socials plan {desk.ids['plan']})" in reason and "changes cadence" in reason
    assert "changes cadence to posts text to linkedin on mon, wed at 18:00" in reason
    assert SETS_UP_RESEARCH not in reason
    assert plan_row(desk.new_session, desk.ids["plan"])["cadence"][0]["time"] == "09:00"


def test_a_keys_change_of_what_the_plan_makes_says_its_new_value_on_the_card(desk):
    reason = _waits(desk, UPDATE, {"plan_id": desk.ids["plan"], "make": {"visual_mix": {"ai_footage": 100}}})
    assert "changes make to visual_mix (ai_footage 100)" in reason
    assert plan_row(desk.new_session, desk.ids["plan"])["make"]["visual_mix"] == {"templates": 100}


@pytest.mark.parametrize("field", SETTINGS)
def test_a_keys_null_for_a_stored_setting_is_refused_by_name_and_the_plan_keeps_it(desk, field):
    before = plan_row(desk.new_session, desk.ids["plan"])
    said = NO_APPROVAL_MODE if field == "approval_mode" else NO_NULL.format(field=field)
    assert _refused(desk, UPDATE, {"plan_id": desk.ids["plan"], field: None}) == said
    assert _as(desk, "update_social_plan", {"plan_id": desk.ids["plan"], field: None}) == {
        "success": False, "error": said}
    after = plan_row(desk.new_session, desk.ids["plan"])
    assert {key: after[key] for key in SETTINGS} == {key: before[key] for key in SETTINGS}


def test_a_keys_change_that_names_a_timed_field_waits_whatever_its_value():
    assert key_waits(None, None, UPDATE, {"plan_id": "p", "research": None}) is True


def test_a_keys_change_where_research_was_never_set_up_waits_and_installs_nothing(desk, monkeypatch):
    from services import socials_research_setup

    installs = []
    monkeypatch.setattr(socials_research_setup, "after_plan_save", lambda db, ws, now: installs.append(ws))
    ws = socials_workspace(desk.new_session, "prd299-w4-no-research")
    try:
        s = desk.new_session()
        plan = seed_plan(s, ws, PLAN)
        s.commit()
        s.close()
        key = mint_server_key(desk.new_session, ws, WRITE)["key"]
        answer = done(desk.client, key, UPDATE, {"plan_id": plan, "name": "Opening weeks"})
        assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", UPDATE)
        (reason,) = grant_reasons(desk.new_session, ws)
        assert "changes name to Opening weeks" in reason and SETS_UP_RESEARCH in reason
        assert plan_row(desk.new_session, plan)["name"] == PLAN and installs == []
    finally:
        drop_workspace(desk.new_session, ws, TABLES)


@pytest.mark.parametrize(("which", "over", "said"), [
    ("plan", {"approval_mode": "series"}, NO_APPROVAL_MODE),
    ("plan", {"sources": {"knowledge": False}}, NO_SWITCH.format(switch="knowledge")),
    ("ended", {"name": "Back again"}, ENDED),
    ("theirs", {"name": "Mine now"}, PLAN_NOT_FOUND),
], ids=["approval-mode", "research-switch", "ended", "another-workspace"])
def test_a_change_the_rule_refuses_is_answered_and_nothing_changes(desk, which, over, said):
    assert _refused(desk, UPDATE, {"plan_id": desk.ids[which], **over}) == said
    assert plan_row(desk.new_session, desk.ids[which])["name"] in (PLAN, ENDED_PLAN, THEIRS)


# ── status ──────────────────────────────────────────────────────────────────

def test_a_keys_pause_runs_on_the_call(desk):
    answer = done(desk.client, desk.key, STATUS, {"plan_id": desk.ids["plan"], "status": "paused"})
    assert answer["plan"]["status"] == "paused" and plan_row(desk.new_session, desk.ids["plan"])["status"] == "paused"
    assert count(desk.new_session, GRANTS, desk.ws) == 0


@pytest.mark.parametrize(("which", "status", "says"), [
    ("paused", "active", "resumes it"), ("plan", "ended", "ends it for good"),
], ids=["resume", "end"])
def test_a_keys_resume_or_end_waits_and_changes_nothing(desk, which, status, says):
    before = plan_row(desk.new_session, desk.ids[which])["status"]
    reason = _waits(desk, STATUS, {"plan_id": desk.ids[which], "status": status})
    assert says in reason and plan_row(desk.new_session, desk.ids[which])["status"] == before


def test_a_move_the_plan_cannot_make_is_refused_and_nobody_is_asked(desk):
    assert _refused(desk, STATUS, {"plan_id": desk.ids["ended"], "status": "active"}) == (
        "a ended plan cannot become active")


# ── delete ──────────────────────────────────────────────────────────────────

def test_a_keys_delete_waits_and_its_card_names_the_plan_its_topics_and_posts(desk):
    reason = _waits(desk, DELETE, {"plan_id": desk.ids["plan"]})
    assert f"'{PLAN}' (Socials plan {desk.ids['plan']})" in reason
    assert "deletes it and the 2 topics of its bank; its 0 posts stay" in reason
    assert plan_row(desk.new_session, desk.ids["plan"]) is not None


def test_another_workspaces_plan_is_not_found_and_nobody_is_asked(desk):
    said = refused(desk.client, desk.key, DELETE, {"plan_id": desk.ids["theirs"]})
    assert PLAN_NOT_FOUND in said and THEIRS not in said
    assert count(desk.new_session, GRANTS, desk.ws) == 0 and plan_row(desk.new_session, desk.ids["theirs"])


def test_granted_the_delete_removes_the_plan_and_its_bank(desk):
    from tests.helpers_prd299_w4_socials import topic_row

    answer = _as(desk, "delete_social_plan", {"plan_id": desk.ids["plan"]})
    assert (answer["success"], answer["name"], answer["posts_kept"]) == (True, PLAN, 0)
    assert plan_row(desk.new_session, desk.ids["plan"]) is None and topic_row(desk.new_session, desk.ids["topic"]) is None


# ── research ────────────────────────────────────────────────────────────────

def test_a_keys_research_waits_and_an_ended_plan_is_not_researched(desk):
    reason = _waits(desk, RESEARCH, {"plan_id": desk.ids["plan"]})
    assert f"'{PLAN}'" in reason and "starts one research run now" in reason
    assert refused(desk.client, desk.key, RESEARCH, {"plan_id": desk.ids["ended"]}) == NOT_RESEARCHED
    assert count(desk.new_session, GRANTS, desk.ws) == 1


@pytest.fixture
def launched(monkeypatch):
    """The research run's start, recorded: who it is triggered by, its metadata and whether it is a key's turn."""
    from core.security.surface import server_key_turn
    from services import socials_plan_research, socials_research_setup

    seen = []

    def launch(db, plan, *, triggered_by, now, metadata=None):
        seen.append((str(plan.id), triggered_by, dict(metadata or {}), server_key_turn()))
        return "research-test"

    monkeypatch.setattr(socials_research_setup, "restore", lambda db, ws, now: "installed")
    monkeypatch.setattr(socials_plan_research, "launch", launch)
    return seen


def test_granted_research_is_recorded_as_the_keys_run_started_with_no_mark(desk, launched):
    answer = _as(desk, "run_social_plan_research", {"plan_id": desk.ids["plan"]})
    assert (answer["success"], answer["execution_id"]) == (True, "research-test"), answer
    assert launched == [(desk.ids["plan"], "api_key", {"api_key": desk.principal}, False)]


def test_research_that_cannot_start_reads_as_one_sentence_to_a_key(desk, monkeypatch):
    from services import socials_plan_research, socials_research_setup

    def no_copy(db, ws, now):
        raise socials_plan_research.ResearchUnavailable("No marketplace copy of the research Playbook here.")

    monkeypatch.setattr(socials_research_setup, "restore", no_copy)
    assert _as(desk, "run_social_plan_research", {"plan_id": desk.ids["plan"]})["error"] == RESEARCH_NOT_STARTED
    agents = _as(desk, "run_social_plan_research", {"plan_id": desk.ids["plan"]}, key=False)
    assert agents["error"] == "No marketplace copy of the research Playbook here."


def test_a_step_of_a_research_run_does_not_start_another(desk, launched):
    from core.models.core import RecipeExecution
    from modules.tools.execution import held_context
    from tests.helpers_prd299_w2_playbooks import seed_playbook

    s = desk.new_session()
    playbook = seed_playbook(s, desk.ws, "Content bank research", [])
    s.add(RecipeExecution(execution_id="research-loop", recipe_id=playbook, workspace_id=UUID(desk.ws),
                          status="running", execution_metadata={"execution_type": "socials_plan_research"}))
    s.commit()
    s.close()
    token = held_context._held.set({"playbook_execution_id": "research-loop"})
    try:
        answer = _as(desk, "run_social_plan_research", {"plan_id": desk.ids["plan"], "_agent_id": 7}, key=False)
    finally:
        held_context._held.reset(token)
    assert answer["success"] is False and "does not start another" in answer["error"] and launched == []


# ── slots ───────────────────────────────────────────────────────────────────

def _slot_key():
    return f"r1|{(datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()}|09:00"


def test_a_keys_slot_move_runs_on_the_call(desk):
    key = _slot_key()
    to = f"{key.split('|')[1]}T11:00:00+00:00"
    answer = done(desk.client, desk.key, MOVE, {"plan_id": desk.ids["plan"], "slot_key": key, "to": to})
    assert (answer["key"], answer["skipped"]) == (key, False)
    assert plan_row(desk.new_session, desk.ids["plan"])["slot_overrides"][key]["to"].startswith(key.split("|")[1])


def test_a_slot_whose_post_is_made_does_not_move(desk):
    from core.models.socials import SocialPost

    key = _slot_key()
    s = desk.new_session()
    s.add(SocialPost(id=uuid4(), workspace_id=UUID(desk.ws), created_by=PERSON, title="Made", content_hash="0" * 64,
                     campaign_id=UUID(desk.ids["plan"]), slot_key=key))
    s.commit()
    s.close()
    assert refused(desk.client, desk.key, MOVE, {"plan_id": desk.ids["plan"], "slot_key": key, "skip": True}) == (
        SLOT_POST_MADE)
    assert key not in (plan_row(desk.new_session, desk.ids["plan"])["slot_overrides"] or {})


# ── every write ─────────────────────────────────────────────────────────────

def test_a_key_without_socials_write_is_refused_each(desk):
    reader = mint_server_key(desk.new_session, desk.ws, READ_ONLY)["key"]
    for action, params in ((CREATE, _new_plan()), (UPDATE, {"plan_id": desk.ids["plan"], "name": "X"}),
                           (STATUS, {"plan_id": desk.ids["plan"], "status": "paused"}),
                           (MOVE, {"plan_id": desk.ids["plan"], "slot_key": _slot_key(), "skip": True})):
        reply = run(desk.client, reader, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert count(desk.new_session, GRANTS, desk.ws) == 0
    assert plan_row(desk.new_session, desk.ids["plan"])["status"] == "active"
