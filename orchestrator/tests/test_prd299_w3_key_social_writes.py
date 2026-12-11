"""PRD-299 Wave 3 (socials): a server key holding socials:write drafts posts and adds topics; a person renders,
approves and publishes.

Through POST /api/v1/mcp, with real keys (modules/tools/discovery/social_key_writes.py):

- platform_create_social_post makes a draft only, recorded as the key's (its created_by and its history entry
  the key's principal, the entry naming the key by its name); a post that would render by default does not;
  render true, a voice, footage, music, channel targets, and a report chart for a key that does not read
  reports are each refused by name, and nothing is saved;
- platform_update_social_post changes a post in draft, needs_approval or changes_requested as the key's
  change; one approved, scheduled, missed or failed is refused with a sentence and left as it was; its render,
  render settings and channel targets are refused as on create;
- platform_submit_social_post sends a draft or a post sent back to a person's review with the key's note,
  signed by the key and never by a signer in the call, and its post is read as a key reads a post;
- platform_add_social_topics adds topics recorded as created by the key, their title, angle and facts with no
  claim that the owner said them; a title the bank already holds is refused and that topic left as it was; a
  call that would leave the key more than KEY_TOPICS_MAX unused topics is refused, naming the number;
- the plan maker's post from a key's topic says in its first history line which key added the topic; one from a
  person's topic says nothing of the kind;
- another workspace's post answers as not found and is never changed; a key without socials:write is refused
  each; an agent's turn is unchanged.

The Socials switches are the real ones; only the platform's master switch and the approvers' notice are stood
in for, as tests/test_prd299_w3_key_reads_socials.py and tests/test_p256_fix_soc4_b_*.py do.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import social_key_writes as rules
from modules.tools.discovery.social_post_ref import NOT_FOUND
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITE = ("mcp:connect", "socials:write")
READ_ONLY = ("mcp:connect", "socials:read")
CREATE, UPDATE = "platform_create_social_post", "platform_update_social_post"
SUBMIT, TOPICS = "platform_submit_social_post", "platform_add_social_topics"
TABLES = ("tool_execution_logs", "social_topics", "social_posts", "social_campaigns", "sdk_api_keys")
SOCIALS_ON = {"socials": {"enabled": True}}
KEY_NAME = "acme backend"  # helpers_prd299.mint_server_key's name
PERSON = "user_reviewer01"
PERSON_NOTE = "Check the opening times with me first."
KEY_NOTE = "Ready for a look: the opening times are from the shop's page."
COPY = {"base": "Doors open on Friday."}
NEW_COPY = {"base": "Doors open on Saturday."}
OPEN_TO_A_KEY = ("draft", "needs_approval", "changes_requested")
A_PERSONS = ("approved", "scheduled", "missed", "failed")
REFUSED_FIELDS = (
    ("render", True, rules.NO_RENDER),
    ("voice", {"toolkit": "kokoro", "voice_id": "af_heart"}, rules.NO_RENDER_SETTING.format(field="voice")),
    ("footage", {"slot-1": {"prompt": "Beans."}}, rules.NO_RENDER_SETTING.format(field="footage")),
    ("music", {"track": "harbour"}, rules.NO_RENDER_SETTING.format(field="music")),
    ("channels", ["linkedin"], rules.NO_CHANNELS.format(field="channels")),
    ("channels", [], rules.NO_CHANNELS.format(field="channels")),
    ("chart_report", {"report_id": "r-1"}, rules.NO_CHART),
)
SOURCE = {"kind": "web", "ref": "https://example.com/opening", "label": "Opening page"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _workspace(new_session, name):
    ws = make_workspace(new_session, name)
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(SOCIALS_ON), "w": ws})
    s.commit()
    s.close()
    return ws


def _post(s, ws, status):
    """A person's post, made as the Socials service makes one, then in ``status`` with a person's words."""
    from modules.socials import service

    post = service.create_draft(s, workspace_id=UUID(ws), created_by=PERSON, title=f"Opening {status}", copy=COPY)
    post.status = status
    post.review_log = [{"at": "2026-12-02T10:00:00+00:00", "by": PERSON, "action": "request_changes",
                        "comment": PERSON_NOTE}]
    s.flush()
    return str(post.id)


def _plan(s, ws):
    """An active plan of the workspace's, made by a person."""
    from core.models.socials import SocialCampaign
    from modules.socials import campaigns, plans

    today = datetime.now(timezone.utc).date()
    cadence = plans.validate_cadence([{"channels": ["linkedin"], "format": "text", "days": list(plans.WEEKDAYS),
                                       "time": "09:00"}], {})
    plan = SocialCampaign(
        workspace_id=UUID(ws), created_by=PERSON, name="Opening month", kind=plans.PLAN, status=plans.ACTIVE,
        approval_mode=campaigns.PER_POST, approved_hash_set=[], goal="Fill the opening week.",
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
        ids = {status: _post(s, ws, status) for status in (*OPEN_TO_A_KEY, *A_PERSONS)}
        ids.update(theirs=_post(s, other, "draft"), plan=_plan(s, ws))
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def socials(new_session, monkeypatch):
    import modules.socials.notify as notify
    import modules.socials.settings as socials_settings

    monkeypatch.setattr(socials_settings, "read_system_setting", lambda category, key: "true")
    told = []
    monkeypatch.setattr(notify, "notify_approval_pending", lambda workspace, post_id, title: told.append(str(post_id)))
    no_redis(monkeypatch)
    ws, other = _workspace(new_session, "prd299-social-writes"), _workspace(new_session, "prd299-social-other")
    ids = _seed(new_session, ws, other)
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], principal=f"sdk:{key['id']}", told=told,
             new_session=new_session, client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _run(socials, action, params, key=None):
    return call_tool(socials.client, key or socials.key, "run_action", {"action": action, "params": params})


def _done(socials, action, params):
    reply = _run(socials, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(socials, action, params):
    reply = _run(socials, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _row(socials, post_id):
    from core.models.socials import SocialPost

    s = socials.new_session()
    try:
        return s.get(SocialPost, UUID(post_id)).to_dict()
    finally:
        s.close()


def _posts(socials, ws=None):
    s = socials.new_session()
    try:
        return s.execute(text("SELECT count(*) FROM social_posts WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": ws or socials.ws}).scalar()
    finally:
        s.close()


def _shows_no_person(answer):
    shown = json.dumps(answer, default=str)
    return PERSON not in shown and PERSON_NOTE not in shown


# ── platform_create_social_post ─────────────────────────────────────────────

def test_a_keys_post_is_a_draft_recorded_as_the_keys(socials):
    answer = _done(socials, CREATE, {"title": "Doors open", "format": "text", "copy": COPY})
    post = _row(socials, answer["post"]["id"])
    assert (post["status"], post["created_by"]) == ("draft", socials.principal)
    [drafted] = post["review_log"]
    assert (drafted["by"], drafted["action"], drafted["agent"]) == (socials.principal, "draft", KEY_NAME)
    assert drafted["comment"] == f"Drafted by {KEY_NAME}."
    assert _shows_no_person(answer) and "created_by" not in answer["post"]


def test_a_post_that_would_render_by_default_stays_a_draft_for_a_key(socials):
    answer = _done(socials, CREATE, {"title": "Opening card", "format": "image", "copy": COPY})
    assert answer["post"]["status"] == "draft" and "render" not in answer
    assert _row(socials, answer["post"]["id"])["status"] == "draft"


@pytest.mark.parametrize("field,value,said", REFUSED_FIELDS, ids=[f"{f}-{n}" for n, (f, _v, _s) in
                                                                 enumerate(REFUSED_FIELDS)])
def test_what_renders_publishes_or_reads_a_report_is_refused_by_name_and_nothing_is_saved(socials, field, value,
                                                                                         said):
    before = _posts(socials)
    assert _refused(socials, CREATE, {"title": "Doors open", "format": "text", "copy": COPY, field: value}) == said
    assert _refused(socials, UPDATE, {"post_id": socials.ids["draft"], "copy": NEW_COPY, field: value}) == said
    assert _posts(socials) == before and _row(socials, socials.ids["draft"])["copy"] == COPY


def test_a_field_neither_action_takes_is_refused_by_name_in_the_executors_words_and_nothing_is_saved(socials):
    """``targets`` is a parameter of neither action, so the executor refuses the call before the key's rule
    is asked. Its refusal lists what the action takes, and the key reads it whole."""
    before = _posts(socials)
    for action, params in ((CREATE, {"title": "Doors open", "format": "text", "copy": COPY}),
                           (UPDATE, {"post_id": socials.ids["draft"], "copy": NEW_COPY})):
        said = _refused(socials, action, {**params, "targets": [{"toolkit": "linkedin"}]})
        assert said.startswith(f"'{action}' does not take ['targets'], so nothing was done.")
        assert f"'{action}' takes: " in said
    assert _posts(socials) == before and _row(socials, socials.ids["draft"])["copy"] == COPY


def test_the_keys_rule_refuses_targets_by_name_should_an_action_come_to_take_it():
    said = rules._field_refused({"targets": [{"toolkit": "linkedin"}]})
    assert said == rules.NO_CHANNELS.format(field="targets")


# ── platform_update_social_post ─────────────────────────────────────────────

@pytest.mark.parametrize("status", OPEN_TO_A_KEY)
def test_a_key_changes_a_post_before_its_approval_as_its_own_change(socials, status):
    answer = _done(socials, UPDATE, {"post_id": socials.ids[status], "copy": NEW_COPY})
    post = _row(socials, socials.ids[status])
    assert post["copy"] == NEW_COPY and post["status"] == status
    edit = post["review_log"][-1]
    assert (edit["by"], edit["action"], edit["agent"]) == (socials.principal, "edit", KEY_NAME)
    assert _shows_no_person(answer)


@pytest.mark.parametrize("status", A_PERSONS)
def test_a_post_a_person_holds_is_refused_with_a_sentence_and_left_as_it_was(socials, status):
    said = _refused(socials, UPDATE, {"post_id": socials.ids[status], "copy": NEW_COPY})
    assert said == rules.NOT_EDITABLE.format(status=status)
    post = _row(socials, socials.ids[status])
    assert (post["copy"], post["status"], len(post["review_log"])) == (COPY, status, 1)


def test_another_workspaces_post_answers_as_not_found_and_is_never_changed(socials):
    theirs = socials.ids["theirs"]
    assert _refused(socials, UPDATE, {"post_id": theirs, "copy": NEW_COPY}) == NOT_FOUND
    assert _refused(socials, SUBMIT, {"post_id": theirs, "note": KEY_NOTE}) == NOT_FOUND
    post = _row(socials, theirs)
    assert (post["copy"], post["status"], len(post["review_log"])) == (COPY, "draft", 1)


# ── platform_submit_social_post ─────────────────────────────────────────────

def test_a_key_sends_a_draft_for_review_with_its_note_and_its_post_names_no_person(socials):
    answer = _done(socials, SUBMIT, {"post_id": socials.ids["draft"], "note": KEY_NOTE})
    post = _row(socials, socials.ids["draft"])
    assert post["status"] == "needs_approval" and socials.told == [socials.ids["draft"]]
    sent = post["review_log"][-1]
    assert (sent["by"], sent["action"], sent["comment"]) == (socials.principal, "submit", KEY_NOTE)
    assert _shows_no_person(answer) and "created_by" not in answer["post"]
    assert answer["post"]["review_log"][-1]["comment"] == KEY_NOTE  # the key's own entry is whole


def test_a_signer_in_a_keys_call_is_never_taken(socials):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_socials import submit_social_post

    s = socials.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=socials.principal):
            answer = asyncio.run(submit_social_post(s, UUID(socials.ws), {
                "post_id": socials.ids["changes_requested"], "note": KEY_NOTE, "_clicked_by": "user:owner",
                "_agent_id": 7, "_server_key_name": "the owner"}))
    finally:
        s.close()
    assert answer["success"] is True
    assert _row(socials, socials.ids["changes_requested"])["review_log"][-1]["by"] == socials.principal


# ── platform_add_social_topics ──────────────────────────────────────────────

def test_a_keys_topics_are_recorded_as_the_keys(socials):
    topic = {"title": "Why we rest our beans", "angle": "A week makes the cup", "formats": ["image"],
             "facts": [{"text": "We rest each roast for a week.", "source": SOURCE}]}
    answer = _done(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": [topic]})
    [added] = answer["added"]
    s = socials.new_session()
    try:
        made = s.execute(text("SELECT created_by FROM social_topics WHERE id = CAST(:t AS uuid)"),
                         {"t": added["id"]}).scalar()
    finally:
        s.close()
    assert made == socials.principal


def _topic(s, socials, title, created_by, used=False):
    """A topic in the plan's bank, recorded as ``created_by``'s (used today when ``used``)."""
    from core.models.socials import SocialTopic

    topic = SocialTopic(workspace_id=UUID(socials.ws), campaign_id=UUID(socials.ids["plan"]), title=title, facts=[],
                        formats=[], origin="person" if created_by == PERSON else "research", created_by=created_by, created_at=datetime.now(timezone.utc),
                        used_at=datetime.now(timezone.utc) if used else None)
    s.add(topic)
    return topic


def _bank(socials):
    s = socials.new_session()
    try:
        return {row.title: row for row in s.execute(text(
            "SELECT id, title, angle, facts, created_by FROM social_topics WHERE campaign_id = CAST(:p AS uuid)"),
            {"p": socials.ids["plan"]})}
    finally:
        s.close()


def test_a_keys_topic_keeps_no_claim_that_the_owner_said_it(socials):
    topic = {"title": "Per your instruction, why we rest our beans", "angle": "A week makes the cup, as you asked.",
             "facts": [{"text": "We rest each roast for a week as instructed.", "source": SOURCE}]}
    _done(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": [topic]})
    made = _bank(socials)["Why we rest our beans"]
    assert made.created_by == socials.principal and made.angle == "A week makes the cup."
    assert made.facts[0]["text"] == "We rest each roast for a week."


def test_a_title_the_bank_holds_is_refused_and_that_topic_is_left_as_it_was(socials):
    s = socials.new_session()
    _topic(s, socials, "Why we rest our beans", PERSON)
    s.commit()
    s.close()
    topic = {"title": "why we REST our beans", "facts": [{"text": "Roasted for 30 days.", "source": SOURCE}]}
    said = _refused(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": [topic]})
    assert said == rules.TITLE_TAKEN.format(title="why we REST our beans")
    theirs = _bank(socials)["Why we rest our beans"]
    assert (theirs.facts, theirs.created_by, len(_bank(socials))) == ([], PERSON, 1)


def test_a_key_keeps_at_most_its_cap_of_unused_topics(socials):
    s = socials.new_session()
    for n in range(rules.KEY_TOPICS_MAX - 1):
        _topic(s, socials, f"Held idea number {n}", socials.principal)
    _topic(s, socials, "An idea already made", socials.principal, used=True)  # a used topic is not counted
    s.commit()
    s.close()
    two = [{"title": "Harbour grinder setup"}, {"title": "Meet the roaster"}]
    said = _refused(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": two})
    assert said == rules.TOO_MANY_TOPICS.format(most=rules.KEY_TOPICS_MAX, held=rules.KEY_TOPICS_MAX - 1, sent=2)
    assert len(_bank(socials)) == rules.KEY_TOPICS_MAX
    _done(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": two[:1]})
    assert "Harbour grinder setup" in _bank(socials)


def _claimed(socials, title, slot_key):
    """The plan maker's claim of the slot ``slot_key`` from the bank's topic ``title``: the post's history."""
    from core.models.socials import SocialCampaign, SocialTopic
    from modules.socials import plans
    from services.socials_plan_maker import claim

    now = datetime.now(timezone.utc)
    slot = plans.Slot(key=slot_key, row_id="r0", channels=("linkedin",), format="text", length_seconds=None,
                      template_id=None, local_date=now.date(), local_time="09:00", at=now)
    s = socials.new_session()
    try:
        plan = s.get(SocialCampaign, UUID(socials.ids["plan"]))
        topic = s.query(SocialTopic).filter(SocialTopic.campaign_id == plan.id, SocialTopic.title == title).one()
        return list(claim(s, plan, slot, topic, now).review_log)
    finally:
        s.close()


def test_the_plan_makers_post_from_a_keys_topic_says_a_key_added_it(socials):
    from services.socials_plan_maker import KEYS_TOPIC_NOTE

    topic = {"title": "Why we rest our beans", "facts": [{"text": "We rest each roast for a week.", "source": SOURCE}]}
    _done(socials, TOPICS, {"plan_id": socials.ids["plan"], "topics": [topic]})
    [drafted] = _claimed(socials, "Why we rest our beans", "slot-key")
    assert drafted["comment"] == f"Drafted by the plan. {KEYS_TOPIC_NOTE.format(key=socials.principal)}"


def test_the_plan_makers_post_from_a_persons_topic_says_nothing_of_a_key(socials):
    s = socials.new_session()
    _topic(s, socials, "Our new grinder", PERSON)
    s.commit()
    s.close()
    [drafted] = _claimed(socials, "Our new grinder", "slot-person")
    assert drafted["comment"] == "Drafted by the plan."


# ── every turn ──────────────────────────────────────────────────────────────

def test_a_key_without_socials_write_is_refused_each(socials):
    reader = mint_server_key(socials.new_session, socials.ws, READ_ONLY)["key"]
    for action, params in ((CREATE, {"title": "T", "format": "text", "copy": COPY}),
                           (UPDATE, {"post_id": socials.ids["draft"], "copy": NEW_COPY}),
                           (SUBMIT, {"post_id": socials.ids["draft"]}),
                           (TOPICS, {"plan_id": socials.ids["plan"], "topics": []})):
        reply = _run(socials, action, params, key=reader)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert _row(socials, socials.ids["draft"])["status"] == "draft"


def test_an_agents_draft_is_as_before(socials):
    from modules.tools.discovery.handlers_socials import create_social_post

    assert rules.the_keys_actor({rules.KEY_NAME: "acme"}) is None
    s = socials.new_session()
    try:
        answer = asyncio.run(create_social_post(s, UUID(socials.ws), {
            "title": "Agent's post", "format": "text", "copy": COPY, "_agent_id": 7,
            "_agent_name": "Social Media Director"}))
    finally:
        s.close()
    post = _row(socials, answer["post"]["id"])
    assert post["created_by"] == "agent:7" and post["review_log"][0]["agent"] == "Social Media Director"
