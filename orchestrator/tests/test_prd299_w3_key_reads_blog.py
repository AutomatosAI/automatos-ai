"""PRD-299 US-301 (blog): a server key holding blog:read reads its workspace's blog posts over MCP.

A blog post carries no team and no person a read gives: blog_posts holds the workspace, the post and an
author's display name, and neither read answers the author or the review columns
(core/models/core.py BlogPost; modules/tools/discovery/handlers_blog.py). The key is the workspace
owner's own, so a draft is read as a published post is. Through POST /api/v1/mcp:

- platform_list_blog_posts lists the workspace's posts: published ones by default, drafts when asked;
- platform_get_blog_post reads one by its id or its slug, with its markdown read through the workspace
  worker, for the key's own workspace only. The worker is stood in for at
  core.services.blog_service.WorkspaceClient, as tests/test_prd264_euai08b_blog_review.py does;
- another workspace's post is never listed, and never read by its id or its slug;
- a key without blog:read is listed neither and is refused both.

The pattern is tests/test_prd299_w1_key_reads_tasks.py: the route, real keys, real handlers, the real
database.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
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

BLOG = ("mcp:connect", "blog:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_HERE = ("platform_get_blog_post", "platform_list_blog_posts")
TABLES = ("tool_execution_logs", "blog_posts", "sdk_api_keys")
PUBLISHED_AT = datetime(2026, 12, 1, 9, 0)
PUBLISHED = ("harbour-blend", "Harbour blend", "published", "# Harbour blend\n\nRoasted on Thursday. Rested a week.")
DRAFT = ("winter-roast", "Winter roast", "draft", "# Winter roast\n\nStill tasting it before it goes out.")
THEIRS = ("spring-menu", "Elsewhere spring menu", "published", "# Elsewhere spring menu\n\nAnother workspace's text.")
POST_KEYS = {"post_id", "title", "slug", "status", "content", "excerpt", "cover_image_url", "tags", "category",
             "published_at", "reading_time_minutes"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Worker:
    """The workspace worker's files, by workspace and path, and every read asked of it."""

    def __init__(self, files):
        self.files = files
        self.reads = []

    def client(self, workspace_id):
        """What ``WorkspaceClient(workspace_id)`` builds: a reader of that workspace's files."""
        return _WorkspaceFiles(self, str(workspace_id))


class _WorkspaceFiles:
    def __init__(self, worker, workspace_id):
        self.worker = worker
        self.workspace_id = workspace_id

    async def read_file(self, path):
        self.worker.reads.append((self.workspace_id, path))
        found = self.worker.files.get((self.workspace_id, path))
        return {"success": False, "error": "not found"} if found is None else {"success": True, "content": found}


def _path(slug):
    return f"content/blog/{slug}.md"


def _seed(new_session, ws, posts):
    """Blog posts in ``ws``, each with its markdown in a workspace file; their ids by slug."""
    from core.models.core import BlogPost

    s = new_session()
    try:
        made = [BlogPost(workspace_id=UUID(ws), author_name="AI Agent", title=title, slug=slug, excerpt=title,
                         content=body[:20], file_path=_path(slug), tags=["coffee"], category="Roasting",
                         status=status, published_at=PUBLISHED_AT if status == "published" else None,
                         reading_time_minutes=1)
                for slug, title, status, body in posts]
        s.add_all(made)
        s.commit()
        return {post.slug: str(post.id) for post in made}
    finally:
        s.close()


@pytest.fixture
def blog(new_session, monkeypatch):
    import core.services.blog_service as blog_service

    ws, other = make_workspace(new_session, "prd299-blog"), make_workspace(new_session, "prd299-blog-other")
    ids = _seed(new_session, ws, (PUBLISHED, DRAFT))
    theirs = _seed(new_session, other, (THEIRS,))
    worker = _Worker({(ws, _path(slug)): body for slug, _title, _status, body in (PUBLISHED, DRAFT)}
                     | {(other, _path(THEIRS[0])): THEIRS[3]})
    monkeypatch.setattr(blog_service, "WorkspaceClient", worker.client)
    key = mint_server_key(new_session, ws, BLOG)
    yield NS(ws=ws, other=other, ids=ids, theirs=theirs[THEIRS[0]], worker=worker, key=key["key"],
             new_session=new_session, client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(blog, name, arguments=None, key=None):
    reply = call_tool(blog.client, key or blog.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_holding_blog_read_is_listed_both_reads(blog):
    listed = {tool["name"] for tool in list_tools(blog.client, blog.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed


def test_a_key_lists_its_published_posts_and_its_drafts_when_asked(blog):
    published = _call(blog, "platform_list_blog_posts")
    assert [row["slug"] for row in published["posts"]] == [PUBLISHED[0]] and published["total"] == 1
    assert published["posts"][0]["post_id"] == blog.ids[PUBLISHED[0]]
    drafts = _call(blog, "run_action", {"action": "platform_list_blog_posts", "params": {"status": "draft"}})
    assert [(row["slug"], row["status"]) for row in drafts["posts"]] == [(DRAFT[0], "draft")]
    assert THEIRS[1] not in str((published, drafts)) and blog.worker.reads == []


def test_a_key_reads_a_post_and_its_markdown_by_id_and_a_draft_by_slug(blog):
    post = _call(blog, "platform_get_blog_post", {"post_id": blog.ids[PUBLISHED[0]]})
    assert set(post) == POST_KEYS
    assert (post["title"], post["status"], post["content"]) == (PUBLISHED[1], "published", PUBLISHED[3])
    assert post["published_at"] == PUBLISHED_AT.isoformat() and post["tags"] == ["coffee"]
    draft = _call(blog, "run_action", {"action": "platform_get_blog_post", "params": {"slug": DRAFT[0]}})
    assert (draft["post_id"], draft["status"], draft["content"]) == (blog.ids[DRAFT[0]], "draft", DRAFT[3])
    assert blog.worker.reads == [(blog.ws, _path(PUBLISHED[0])), (blog.ws, _path(DRAFT[0]))]


def test_another_workspaces_post_is_never_listed_or_read(blog):
    for status in ("published", "draft", "archived"):
        listed = _call(blog, "platform_list_blog_posts", {"status": status})
        assert THEIRS[1] not in str(listed) and blog.theirs not in str(listed), status
    for arguments in ({"post_id": blog.theirs}, {"slug": THEIRS[0]}):
        reply = call_tool(blog.client, blog.key, "platform_get_blog_post", arguments)
        assert reply["isError"] is True, arguments
        assert THEIRS[1] not in tool_text(reply) and THEIRS[3] not in tool_text(reply)
    assert all(ws == blog.ws for ws, _path_read in blog.worker.reads)


def test_a_key_without_blog_read_is_listed_neither_and_refused_both(blog):
    board = mint_server_key(blog.new_session, blog.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(blog.client, board, list_all=True)}
    assert listed and listed.isdisjoint(OFFERED_HERE)
    for name, params in (("platform_get_blog_post", {"slug": PUBLISHED[0]}), ("platform_list_blog_posts", {})):
        by_name = call_tool(blog.client, board, name, params)
        via_run = call_tool(blog.client, board, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
    assert blog.worker.reads == []
