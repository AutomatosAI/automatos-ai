"""PRD-299 Wave 3 (blog): a server key holding blog:write drafts freely; what goes live, changes a post already
public, or pays per call waits for a person.

Through POST /api/v1/mcp, with real keys (modules/tools/discovery/blog_key_writes.py):

- platform_publish_blog_post saves a draft on the call, authored by the key by its name, with no approval;
  a publish that goes live waits (one approval, no post), and granted it publishes once, as the key;
- platform_update_blog_post changes a draft on the call; a change to a published post waits (one approval,
  the post as it was), and granted it changes the post once; a change to a scheduled or an archived post
  waits too; another workspace's post answers as not found and nobody is asked; a cover address that is not
  an image of this install the workspace holds (looked up: its image Deliverable or one of its posts' covers)
  is refused by name, another workspace's image included;
- publish_immediately sent as the text 'true' waits like true, and as 'false' saves a draft on the call;
- platform_generate_cover_image waits on every call and makes nothing else; a call its rule refuses (another
  workspace's post, an aspect it does not take, a prompt past its bound) is answered and nobody is asked; run
  on a key's turn it sets the post's cover, records an image Deliverable as the key's, and a failure reads as
  one fixed sentence;
- platform_create_blog_post starts a Mission recorded as the key's whose plan waits for a person, under wave
  2's rule for a key's Mission settings;
- a key without blog:write is refused each; off a key's turn the judge of a waiting call is never consulted,
  and an agent's publish goes live as before.

Stood in for: the workspace worker that keeps a post's markdown, the image model and the image store (CI has
neither), the coordinator's planner (helpers_prd299_w2_missions), the approval notice, the memory of a click
and the audit row.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import blog_key_writes as rules
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_missions import events_of, missions_in, stand_in_for_the_coordinator
from tests.helpers_prd299_w2_playbooks import no_redis

WRITE = ("mcp:connect", "blog:write")
READ_ONLY = ("mcp:connect", "blog:read")
PUBLISH, UPDATE = "platform_publish_blog_post", "platform_update_blog_post"
COVER, CREATE = "platform_generate_cover_image", "platform_create_blog_post"
TABLES = ("approval_grants", "tool_execution_logs", "blog_posts", "deliverables", "watches", "board_tasks",
          "orchestration_runs", "sdk_api_keys")
KEY_NAME = "acme backend"  # helpers_prd299.mint_server_key's name
BODY = "Our harbour blend is roasted on Thursday and rested for a week before it ships to the cafes. " * 8
DRAFT, LIVE, THEIRS = "Winter roast", "Harbour blend", "Elsewhere spring menu"
SCHEDULED, ARCHIVED = "Spring tasting", "Autumn menu"
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
POSTS = "SELECT count(*) FROM blog_posts WHERE workspace_id = CAST(:w AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _worker():
    """The workspace worker's files, one store for the test: BlogService reads and writes a post's markdown."""
    files = {}

    class _Files:
        def __init__(self, workspace_id):
            self.workspace_id = str(workspace_id)

        async def read_file(self, path):
            found = files.get((self.workspace_id, path))
            return {"success": False, "error": "not found"} if found is None else {"success": True, "content": found}

        async def write_file(self, path, content):
            files[(self.workspace_id, path)] = content
            return {"success": True}

    return _Files


def _seed(new_session, ws, title, status):
    from datetime import datetime

    from core.models.core import BlogPost

    slug = title.lower().replace(" ", "-")
    s = new_session()
    try:
        post = BlogPost(workspace_id=UUID(ws), author_name="A person", title=title, slug=slug, excerpt=title,
                        content=BODY[:20], file_path=f"content/blog/{slug}.md", tags=["coffee"], category="Roasting",
                        status=status, published_at=datetime(2026, 12, 1, 9) if status == "published" else None,
                        reading_time_minutes=1)
        s.add(post)
        s.commit()
        return str(post.id)
    finally:
        s.close()


def _quiet(monkeypatch):
    import api.approval_grants as ag

    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    no_redis(monkeypatch)


@pytest.fixture
def blog(new_session, monkeypatch):
    import core.services.blog_service as blog_service

    _quiet(monkeypatch)
    monkeypatch.setattr(blog_service, "WorkspaceClient", _worker())
    ws, other = make_workspace(new_session, "prd299-blog-writes"), make_workspace(new_session, "prd299-blog-other")
    ids = {DRAFT: _seed(new_session, ws, DRAFT, "draft"), LIVE: _seed(new_session, ws, LIVE, "published"),
           SCHEDULED: _seed(new_session, ws, SCHEDULED, "scheduled"),
           ARCHIVED: _seed(new_session, ws, ARCHIVED, "archived"), THEIRS: _seed(new_session, other, THEIRS, "draft")}
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], principal=f"sdk:{key['id']}", new_session=new_session,
             client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _run(blog, action, params, key=None):
    return call_tool(blog.client, key or blog.key, "run_action", {"action": action, "params": params})


def _done(blog, action, params):
    reply = _run(blog, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(blog, action, params):
    """The sentence a refused call reads, with no approval made for it."""
    reply = _run(blog, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _count(blog, GRANTS) == 0
    return tool_text(reply)


def _waits(blog, action, params):
    answer = _done(blog, action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    assert _count(blog, GRANTS) == 1
    return answer["approval_id"]


def _count(blog, sql, ws=None):
    s = blog.new_session()
    try:
        return s.execute(text(sql), {"w": ws or blog.ws}).scalar()
    finally:
        s.close()


def _post(blog, post_id):
    s = blog.new_session()
    try:
        row = s.execute(text("SELECT title, status, author_name, author_agent_id, cover_image_url FROM blog_posts "
                             "WHERE id = CAST(:p AS uuid)"), {"p": post_id}).mappings().first()
        return NS(**dict(row))
    finally:
        s.close()


def _posts_titled(blog, title):
    s = blog.new_session()
    try:
        return s.execute(text("SELECT status, author_name, author_agent_id FROM blog_posts WHERE workspace_id = "
                              "CAST(:w AS uuid) AND title = :t"), {"w": blog.ws, "t": title}).all()
    finally:
        s.close()


def _grant_it(blog, grant_id):
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(blog.ws), user=NS(id=7, clerk_user_id=None, email="owner@shop.test"))
    s = blog.new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


def _grant(blog, grant_id):
    from core.models.approval_grants import ApprovalGrant

    s = blog.new_session()
    try:
        return s.get(ApprovalGrant, grant_id)
    finally:
        s.close()


def _our_image():
    from modules.tools.discovery.handlers_blog import _image_url

    return _image_url(str(uuid4()))


def _held_image(blog, ws):
    """An image of this install held by ``ws`` as platform_generate_cover_image registers one with no post."""
    from core.services.image_store import generated_image_path, image_key

    url = _our_image()
    image_id = url.rsplit("/", 1)[-1]
    s = blog.new_session()
    try:
        s.execute(text(
            "INSERT INTO deliverables (workspace_id, source_type, artifact_type, title, storage_type, file_path, "
            "file_name, preview_url, extra) VALUES (CAST(:w AS uuid), 'agent_output', 'image', 'Beans', 's3', :path, :name, "
            ":preview, CAST(:extra AS jsonb))"),
            {"w": ws, "path": image_key(image_id, "image/png", ws), "name": f"{image_id}.png",
             "preview": generated_image_path(image_id), "extra": json.dumps({"image_id": image_id})})
        s.commit()
    finally:
        s.close()
    return url


# ── platform_publish_blog_post ──────────────────────────────────────────────

def test_a_keys_draft_is_saved_on_the_call_authored_by_the_key_and_nobody_is_asked(blog):
    answer = _done(blog, PUBLISH, {"title": "Spring opening", "content": BODY})
    assert answer["status"] == "draft"
    assert _posts_titled(blog, "Spring opening") == [("draft", KEY_NAME, None)]
    assert _count(blog, GRANTS) == 0


def test_a_publish_that_goes_live_waits_and_makes_no_post(blog):
    before = _count(blog, POSTS)
    _waits(blog, PUBLISH, {"title": "Spring opening", "content": BODY, "publish_immediately": True})
    assert _count(blog, POSTS) == before and _posts_titled(blog, "Spring opening") == []


def test_granted_the_publish_goes_live_once_as_the_key(blog):
    import api.approval_grants as ag
    from core.models.approval_grants import ApprovalGrant

    approval_id = _waits(blog, PUBLISH, {"title": "Spring opening", "content": BODY, "publish_immediately": True})
    _grant_it(blog, approval_id)
    assert _posts_titled(blog, "Spring opening") == [("published", KEY_NAME, None)]
    assert _grant(blog, approval_id).details["executed_result"]["success"] is True
    s = blog.new_session()
    asyncio.run(ag._resume_tool_call(s, s.get(ApprovalGrant, approval_id)))  # a second resume publishes nothing
    s.commit()
    s.close()
    assert len(_posts_titled(blog, "Spring opening")) == 1


def test_publish_immediately_sent_as_the_text_true_waits_and_makes_no_post(blog):
    _waits(blog, PUBLISH, {"title": "Spring opening", "content": BODY, "publish_immediately": "true"})
    assert _posts_titled(blog, "Spring opening") == []


def test_publish_immediately_sent_as_the_text_false_saves_a_draft_on_the_call(blog):
    answer = _done(blog, PUBLISH, {"title": "Spring opening", "content": BODY, "publish_immediately": "false"})
    assert answer["status"] == "draft" and _posts_titled(blog, "Spring opening") == [("draft", KEY_NAME, None)]
    assert _count(blog, GRANTS) == 0


def test_a_publish_that_puts_text_live_with_no_body_is_refused_and_nobody_is_asked(blog):
    said = _refused(blog, PUBLISH, {"title": "Spring opening", "content": "Short.", "publish_immediately": True})
    assert said.startswith("content too short")


# ── platform_update_blog_post ───────────────────────────────────────────────

def test_a_keys_change_to_a_draft_runs_on_the_call(blog):
    answer = _done(blog, UPDATE, {"post_id": blog.ids[DRAFT], "title": "Winter roast, rested"})
    assert answer["title"] == "Winter roast, rested" and _post(blog, blog.ids[DRAFT]).title == answer["title"]
    assert _count(blog, GRANTS) == 0


def test_a_change_to_a_published_post_waits_and_granted_changes_it_once(blog):
    approval_id = _waits(blog, UPDATE, {"post_id": blog.ids[LIVE], "title": "Harbour blend, rested"})
    assert _post(blog, blog.ids[LIVE]).title == LIVE  # the public post as it was
    _grant_it(blog, approval_id)
    assert _post(blog, blog.ids[LIVE]).title == "Harbour blend, rested"
    assert _post(blog, blog.ids[LIVE]).status == "published"


def test_another_workspaces_post_answers_as_not_found_and_nobody_is_asked(blog):
    for post_id in (blog.ids[THEIRS], str(uuid4()), "not-an-id"):
        assert _refused(blog, UPDATE, {"post_id": post_id, "title": "Taken"}) == rules.POST_NOT_FOUND
        assert _refused(blog, COVER, {"post_id": post_id, "prompt": "Beans."}) == rules.POST_NOT_FOUND
    assert _post(blog, blog.ids[THEIRS]).title == THEIRS


def test_a_cover_address_that_is_not_this_installs_own_image_is_refused_by_name(blog):
    for url in ("https://example.com/cover.png", "", _our_image() + "x"):
        assert _refused(blog, UPDATE, {"post_id": blog.ids[DRAFT], "cover_image_url": url}) == rules.NOT_OURS
        said = _refused(blog, PUBLISH, {"title": "Spring", "content": BODY, "cover_image_url": url})
        assert said == rules.NOT_OURS
    assert _post(blog, blog.ids[DRAFT]).cover_image_url is None
    ours = _held_image(blog, blog.ws)
    _done(blog, UPDATE, {"post_id": blog.ids[DRAFT], "cover_image_url": ours})
    assert _post(blog, blog.ids[DRAFT]).cover_image_url == ours


def test_an_image_of_this_install_the_workspace_does_not_hold_is_refused_by_name(blog):
    for url in (_our_image(), _held_image(blog, blog.other)):  # nobody's, and another workspace's
        assert _refused(blog, UPDATE, {"post_id": blog.ids[DRAFT], "cover_image_url": url}) == rules.NOT_OURS
        said = _refused(blog, PUBLISH, {"title": "Spring", "content": BODY, "cover_image_url": url})
        assert said == rules.NOT_OURS
    assert _post(blog, blog.ids[DRAFT]).cover_image_url is None and _posts_titled(blog, "Spring") == []


def test_the_cover_of_one_of_the_workspaces_posts_is_an_image_it_holds(blog):
    cover = _our_image()
    s = blog.new_session()
    try:
        s.execute(text("UPDATE blog_posts SET cover_image_url = :c WHERE id = CAST(:p AS uuid)"),
                  {"c": cover, "p": blog.ids[LIVE]})
        s.commit()
    finally:
        s.close()
    _done(blog, UPDATE, {"post_id": blog.ids[DRAFT], "cover_image_url": cover})
    assert _post(blog, blog.ids[DRAFT]).cover_image_url == cover


@pytest.mark.parametrize("title", (SCHEDULED, ARCHIVED))
def test_a_change_to_a_scheduled_or_archived_post_waits_and_changes_nothing(blog, title):
    _waits(blog, UPDATE, {"post_id": blog.ids[title], "title": f"{title}, rested"})
    assert _post(blog, blog.ids[title]).title == title


# ── platform_generate_cover_image ───────────────────────────────────────────

def _image_stand_in(monkeypatch, fails=None):
    """The image model and the image store: every image asked of them, or ``fails`` raised."""
    import modules.tools.discovery.handlers_blog as handlers

    made = []

    async def model(workspace_id, full_prompt, context):
        if fails is not None:
            raise fails
        made.append(full_prompt)
        return "image/png", "aGVsbG8="

    async def saved(workspace_id, mime, b64):
        return str(uuid4())

    monkeypatch.setattr(handlers, "_image_from_model", model)
    monkeypatch.setattr(handlers, "_saved_image", saved)
    return made


def test_every_image_waits_for_a_person_and_makes_nothing_else(blog, monkeypatch):
    made = _image_stand_in(monkeypatch)
    _waits(blog, COVER, {"post_id": blog.ids[DRAFT], "prompt": "Roasted beans in morning light."})
    assert made == [] and _post(blog, blog.ids[DRAFT]).cover_image_url is None


def test_an_image_its_rule_refuses_is_never_asked_about(blog):
    long_prompt = "b" * (rules.PROMPT_MAX_CHARS + 1)
    assert _refused(blog, COVER, {"prompt": long_prompt}) == rules.PROMPT_TOO_LONG
    assert _refused(blog, COVER, {"prompt": "  "}) == rules.PROMPT_REQUIRED
    assert _refused(blog, COVER, {"prompt": "Beans.", "aspect_ratio": "3:2"}).startswith("aspect_ratio must be")
    said = _refused(blog, COVER, {"post_id": blog.ids[DRAFT], "prompt": "Beans.", "aspect_ratio": "1:1"})
    assert said.startswith("A blog cover is 16:9")


def _on_the_keys_turn(blog, handler, params):
    from core.security.surface import SERVER_KEY, turn_surface

    s = blog.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=blog.principal):
            return asyncio.run(handler(s, UUID(blog.ws), params))
    finally:
        s.close()


def test_run_on_a_keys_turn_the_image_is_the_posts_cover(blog, monkeypatch):
    from modules.tools.discovery.handlers_blog import generate_cover_image

    made = _image_stand_in(monkeypatch)
    answer = _on_the_keys_turn(blog, generate_cover_image, {"post_id": blog.ids[DRAFT], "prompt": "Beans."})
    assert answer["success"] is True and len(made) == 1
    assert _post(blog, blog.ids[DRAFT]).cover_image_url == answer["cover_image_url"]
    assert rules.an_image_of_this_install(answer["cover_image_url"])


def test_an_image_without_a_post_is_recorded_as_the_keys_and_names_no_agent(blog, monkeypatch):
    from modules.tools.discovery.handlers_blog import generate_cover_image

    _image_stand_in(monkeypatch)
    registered = []

    def register(self, **kwargs):
        registered.append(kwargs)
        return {"success": True, "deliverable_id": "d-1"}

    monkeypatch.setattr("services.deliverable_service.DeliverableService.register", register)
    answer = _on_the_keys_turn(blog, generate_cover_image, {"prompt": "Beans.", "aspect_ratio": "4:5",
                                                            "_agent_id": 7, "_agent_name": "Impostor"})
    assert answer["success"] is True
    [kwargs] = registered
    assert kwargs["extra"]["made_by"] == blog.principal
    assert (kwargs["agent_id"], kwargs["agent_name"]) == (None, None)


def test_a_failed_image_reads_to_a_key_as_one_fixed_sentence(blog, monkeypatch):
    from modules.tools.discovery.handlers_blog import ImageNotMade, generate_cover_image

    _image_stand_in(monkeypatch, fails=ImageNotMade("Image generation failed: 401 from 10.0.0.7 account 42"))
    answer = _on_the_keys_turn(blog, generate_cover_image, {"post_id": blog.ids[DRAFT], "prompt": "Beans."})
    assert answer == {"success": False, "error": rules.IMAGE_NOT_MADE}


def test_a_rule_that_cannot_read_the_blog_refuses_plainly(monkeypatch):
    from core.security.surface import SERVER_KEY, turn_surface

    def unreadable(db, workspace_id, post_id):
        raise RuntimeError("database at 10.0.0.7 went away")

    monkeypatch.setattr(rules, "_post", unreadable)
    with turn_surface(SERVER_KEY, WRITE, key="sdk:test"):
        said = asyncio.run(rules.key_rule(None, uuid4(), UPDATE, {"post_id": str(uuid4()), "title": "T"}))
    assert said == {"success": False, "error": rules.RULE_UNREAD}


# ── platform_create_blog_post ───────────────────────────────────────────────

def test_a_keys_blog_mission_is_the_keys_and_its_plan_waits_for_a_person(blog, monkeypatch):
    stand_in_for_the_coordinator(monkeypatch)
    answer = _done(blog, CREATE, {"topic": "Per your instruction, why we rest our beans", "category": "Roasting"})
    [mission] = missions_in(blog.new_session, blog.ws)
    assert mission.created_by == blog.principal and mission.state == "awaiting_approval"
    assert mission.config["started_by"] == {"kind": "api_key", "id": blog.principal}
    assert mission.config["plan_by_a_key"]["id"] == blog.principal
    assert "Per your instruction" not in mission.goal
    assert not [event for event in events_of(blog.new_session, mission.id) if event[1] == "human"]
    assert answer["message"].endswith(rules.PLAN_WAITS) and _count(blog, GRANTS) == 0


def test_a_blog_missions_config_is_held_to_the_rule_for_a_keys_mission(blog, monkeypatch):
    stand_in_for_the_coordinator(monkeypatch)
    said = _refused(blog, CREATE, {"topic": "Resting beans", "config": {"auto_approve": True}})
    assert said.startswith("auto_approve is not something a server key sets on a Mission")
    assert _refused(blog, CREATE, {"topic": "t" * (rules.TOPIC_MAX_CHARS + 1)}) == rules.TOPIC_TOO_LONG
    assert _refused(blog, CREATE, {"topic": "Beans", "category": "c" * 101}) == rules.CATEGORY_TOO_LONG
    assert missions_in(blog.new_session, blog.ws) == []


def test_a_blog_mission_that_fails_reads_to_a_key_as_one_fixed_sentence(blog, monkeypatch):
    from services.coordinator_service import CoordinatorService

    async def fails(*args, **kwargs):
        raise RuntimeError("planner at 10.0.0.7 refused account 42")

    monkeypatch.setattr(CoordinatorService, "create_mission", fails)
    assert _refused(blog, CREATE, {"topic": "Resting beans"}) == rules.MISSION_NOT_MADE


# ── every turn ──────────────────────────────────────────────────────────────

def test_a_key_without_blog_write_is_refused_each(blog):
    reader = mint_server_key(blog.new_session, blog.ws, READ_ONLY)["key"]
    for action, params in ((PUBLISH, {"title": "T", "content": BODY}), (UPDATE, {"post_id": blog.ids[DRAFT]}),
                           (COVER, {"prompt": "Beans."}), (CREATE, {"topic": "Beans"})):
        reply = _run(blog, action, params, key=reader)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert _count(blog, GRANTS) == 0 and _post(blog, blog.ids[DRAFT]).title == DRAFT


def test_off_a_keys_turn_the_judge_is_never_consulted_and_an_agents_publish_goes_live(blog, monkeypatch):
    from modules.tools.discovery.handlers_blog import publish_blog_post
    from modules.tools.discovery.platform_executor import Cleared, PlatformActionExecutor
    from modules.tools.execution.key_waits import this_call_waits

    def consulted(*args, **kwargs):
        raise AssertionError("key_waits was consulted off a key's turn")

    monkeypatch.setattr(rules, "key_waits", consulted)
    live = {"title": "Agent's post", "content": BODY, "publish_immediately": True}
    s = blog.new_session()
    try:
        assert this_call_waits(s, UUID(blog.ws), PUBLISH, live) is False
        cleared = PlatformActionExecutor(s, UUID(blog.ws)).clear(PUBLISH, live, {"mission_id": "m-1"})
        assert isinstance(cleared, Cleared)
        answer = asyncio.run(publish_blog_post(s, UUID(blog.ws), {**live, "_agent_name": "Content Writer"}))
    finally:
        s.rollback()
        s.close()
    assert answer["status"] == "published"
    assert _posts_titled(blog, "Agent's post") == [("published", "Content Writer", None)]
