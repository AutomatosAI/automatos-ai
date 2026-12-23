"""PRD-299 Wave 4 (blog): platform_set_blog_post_status moves a post to published, draft or archived.

Through POST /api/v1/mcp with real keys (modules/tools/discovery/blog_status_key_writes.py):

- a key's change of a post's status waits for a person, with one approval naming the post by its title and the
  status from and to, and the post as it was; granted, the post moves once;
- a call naming the status the post has already is answered on the call and changes nothing;
- another workspace's post, a post that does not exist and a status the action does not take are answered and
  nobody is asked;
- the run on a key's turn gives the post by the fields a key reads, never who wrote it;
- off a key's turn each status runs the blog's own function (published sets the date, draft clears it, archived
  takes the post off the blog), and a key without blog:write is refused;
- on a person's chat turn the action is owner-only, and its card says the post and the status from and to.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import blog_status_key_writes as rules
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w3_outside import grant, grant_it, grants, on_a_keys_turn, quiet, refused, run, waits

WRITE = ("mcp:connect", "blog:write")
READ_ONLY = ("mcp:connect", "blog:read")
SET_STATUS = "platform_set_blog_post_status"
TABLES = ("approval_grants", "tool_execution_logs", "blog_posts", "sdk_api_keys")
DRAFT, LIVE, ARCHIVED, THEIRS = "Winter roast", "Harbour blend", "Autumn menu", "Elsewhere spring menu"
POST = "SELECT status, published_at FROM blog_posts WHERE id = CAST(:p AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, title, status):
    from core.models.core import BlogPost

    slug = title.lower().replace(" ", "-")
    s = new_session()
    try:
        post = BlogPost(workspace_id=UUID(ws), author_name="A person", title=title, slug=slug, excerpt=title,
                        content="Short body.", file_path=f"content/blog/{slug}.md", tags=["coffee"],
                        category="Roasting", status=status,
                        published_at=datetime(2026, 12, 1, 9) if status == "published" else None,
                        reading_time_minutes=1)
        s.add(post)
        s.commit()
        return str(post.id)
    finally:
        s.close()


@pytest.fixture
def blog(new_session, monkeypatch):
    quiet(monkeypatch)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-blog-status"), make_workspace(new_session, "prd299-w4-other")
    ids = {DRAFT: _seed(new_session, ws, DRAFT, "draft"), LIVE: _seed(new_session, ws, LIVE, "published"),
           ARCHIVED: _seed(new_session, ws, ARCHIVED, "archived"), THEIRS: _seed(new_session, other, THEIRS, "draft")}
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, ids=ids, key=key["key"], key_id=key["id"], client=route_client(monkeypatch),
             new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _post(blog, title):
    s = blog.new_session()
    try:
        return tuple(s.execute(text(POST), {"p": blog.ids[title]}).first())
    finally:
        s.close()


def _handler(blog, params, scopes=None):
    from modules.tools.discovery.handlers_blog_status import set_blog_post_status

    s = blog.new_session()
    try:
        if scopes is None:
            return asyncio.run(set_blog_post_status(s, UUID(blog.ws), params))
        with on_a_keys_turn(scopes):
            return asyncio.run(set_blog_post_status(s, UUID(blog.ws), params))
    finally:
        s.close()


@pytest.mark.parametrize("title, status, was", [(DRAFT, "published", "draft"), (LIVE, "draft", "published"),
                                                (LIVE, "archived", "published")])
def test_a_keys_status_change_waits_and_changes_nothing(blog, title, status, was):
    before = _post(blog, title)
    approval_id = waits(run(blog.client, blog.key, SET_STATUS, {"post_id": blog.ids[title], "status": status}),
                        SET_STATUS)
    assert grants(blog.new_session, blog.ws) == 1
    card = grant(blog.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{blog.key_id}"
    assert f"'{title}' (blog post {blog.ids[title]})" in card.reason and f"status {was} → {status}" in card.reason
    assert _post(blog, title) == before


def test_granted_the_post_goes_live_once(blog):
    approval_id = waits(run(blog.client, blog.key, SET_STATUS, {"post_id": blog.ids[DRAFT], "status": "published"}),
                        SET_STATUS)
    grant_it(blog.new_session, blog.ws, approval_id)
    status, published_at = _post(blog, DRAFT)
    assert status == "published" and published_at is not None
    assert grant(blog.new_session, approval_id).details["executed_result"]["success"] is True


def test_a_call_naming_the_status_the_post_has_is_answered_on_the_call(blog):
    reply = run(blog.client, blog.key, SET_STATUS, {"post_id": blog.ids[LIVE], "status": "published"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["changed"], answer["status_was"], answer["post"]["status"]) == (False, "published", "published")
    assert grants(blog.new_session, blog.ws) == 0


def test_a_call_the_rule_refuses_is_answered_and_nobody_is_asked(blog):
    from modules.tools.discovery.blog_key_writes import POST_NOT_FOUND

    for post_id in (blog.ids[THEIRS], str(uuid4()), "not-an-id"):
        said = refused(run(blog.client, blog.key, SET_STATUS, {"post_id": post_id, "status": "published"}))
        assert said == POST_NOT_FOUND
    said = refused(run(blog.client, blog.key, SET_STATUS, {"post_id": blog.ids[DRAFT], "status": "deleted"}))
    assert said == rules.STATUS_ONE_OF
    assert grants(blog.new_session, blog.ws) == 0 and _post(blog, DRAFT)[0] == "draft"


def test_on_a_keys_turn_the_post_reads_as_a_key_reads_it(blog):
    answer = _handler(blog, {"post_id": blog.ids[DRAFT], "status": "published"}, scopes=WRITE)
    assert answer["success"] is True and answer["changed"] is True and answer["status_was"] == "draft"
    assert set(answer["post"]) <= set(rules.KEY_POST_FIELDS) and answer["post"]["title"] == DRAFT
    assert "author_name" not in answer["post"] and "author_agent_id" not in answer["post"]


def test_the_run_on_a_keys_turn_meets_the_rule_again(blog):
    from modules.tools.discovery.blog_key_writes import POST_NOT_FOUND

    answer = _handler(blog, {"post_id": blog.ids[THEIRS], "status": "archived"}, scopes=WRITE)
    assert answer == {"success": False, "error": POST_NOT_FOUND}


def test_off_a_keys_turn_each_status_runs_the_blogs_own_function(blog):
    published = _handler(blog, {"post_id": blog.ids[ARCHIVED], "status": "published"})
    assert published["post"]["author_name"] == "A person" and _post(blog, ARCHIVED)[0] == "published"
    assert _post(blog, ARCHIVED)[1] is not None
    assert _handler(blog, {"post_id": blog.ids[ARCHIVED], "status": "draft"})["changed"] is True
    assert _post(blog, ARCHIVED) == ("draft", None)
    assert _handler(blog, {"post_id": blog.ids[ARCHIVED], "status": "archived"})["post"]["status"] == "archived"
    assert _post(blog, ARCHIVED)[0] == "archived"


def test_a_key_without_blog_write_is_refused(blog, new_session):
    reader = mint_server_key(new_session, blog.ws, READ_ONLY)["key"]
    said = refused(run(blog.client, reader, SET_STATUS, {"post_id": blog.ids[DRAFT], "status": "published"}))
    assert said == SERVER_KEY_REFUSAL and _post(blog, DRAFT)[0] == "draft"


def test_on_a_persons_chat_the_change_is_owner_only_and_its_card_says_the_change(blog):
    from modules.tools.discovery import owner_only
    from modules.tools.discovery.card_question import READERS

    assert owner_only.is_owner_only(SET_STATUS, {}) and owner_only.VERBS[SET_STATUS]
    s = blog.new_session()
    try:
        lines = READERS[SET_STATUS](s, UUID(blog.ws), SET_STATUS, {"post_id": blog.ids[LIVE], "status": "archived"})
    finally:
        s.close()
    assert lines == [f"- post: {LIVE}", "- status: published → archived"]
