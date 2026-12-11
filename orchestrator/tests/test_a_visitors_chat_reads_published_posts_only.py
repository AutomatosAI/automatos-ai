"""A website visitor's chat reads the workspace's published blog posts only.

``platform_list_blog_posts`` and ``platform_get_blog_post`` are offered on every
widget turn. On a visitor's turn the list answers published posts whatever status
the call names, and a post that is not published answers exactly as a post that
does not exist. Every other turn reads as before. A limit that is not a whole
number of at least one and a post id that is not a UUID are refused with a plain
answer.
"""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from modules.tools.discovery.handlers_blog import get_blog_post, list_blog_posts

STATUSES = ("draft", "published", "archived")


def _visitors_turn():
    from core.security.surface import WIDGET, turn_surface

    return turn_surface(WIDGET, ("chat",))


def _posts(db, workspace_id: UUID) -> dict:
    """One post per status, its body kept on the row; rolled back with ``db_session``."""
    from core.models.core import BlogPost

    rows = {status: BlogPost(workspace_id=workspace_id, author_name="Auto", title=f"The {status} post",
                             slug=f"the-{status}-post", content=f"The {status} body.", status=status)
            for status in STATUSES}
    db.add_all(rows.values())
    db.flush()
    return rows


def _listed(db, workspace_id: UUID, params: dict) -> list:
    reply = asyncio.run(list_blog_posts(db, workspace_id, params))
    return sorted(post["status"] for post in reply["posts"])


def test_a_visitors_chat_lists_published_posts_whatever_status_it_names(db_session, seed_workspace):
    workspace_id = UUID(seed_workspace())
    _posts(db_session, workspace_id)

    with _visitors_turn():
        for status in ("draft", "archived", None):
            assert _listed(db_session, workspace_id, {"status": status}) == ["published"]
    assert _listed(db_session, workspace_id, {"status": "draft"}) == ["draft"]
    assert _listed(db_session, workspace_id, {"status": None}) == sorted(STATUSES)


def test_a_visitors_chat_reads_a_post_that_is_not_published_as_one_that_does_not_exist(db_session, seed_workspace):
    workspace_id = UUID(seed_workspace())
    rows = _posts(db_session, workspace_id)

    def read(params: dict) -> dict:
        return asyncio.run(get_blog_post(db_session, workspace_id, params))

    with _visitors_turn():
        missing = read({"post_id": str(uuid4())})
        for status in ("draft", "archived"):
            assert read({"post_id": str(rows[status].id)}) == missing
            assert read({"slug": rows[status].slug}) == missing
        assert read({"slug": rows["published"].slug})["content"] == "The published body."
    assert read({"slug": rows["draft"].slug})["content"] == "The draft body."


def test_a_limit_that_is_not_a_whole_number_of_at_least_one_is_refused(db_session, seed_workspace):
    workspace_id = UUID(seed_workspace())
    _posts(db_session, workspace_id)

    for limit in ("ten", 2.5, [5], True, 0, -1, "-5"):
        reply = asyncio.run(list_blog_posts(db_session, workspace_id, {"limit": limit}))
        assert reply == {"success": False, "error": "limit must be a whole number"}
    reply = asyncio.run(list_blog_posts(db_session, workspace_id, {"limit": "5"}))
    assert reply["success"] is True and reply["total"] == 1


def test_a_post_id_that_is_not_a_uuid_is_refused():
    reply = asyncio.run(get_blog_post(None, uuid4(), {"post_id": "not-a-post-id"}))
    assert reply == {"success": False, "error": "post_id must be a UUID"}
