"""An update of many rows that sets only columns the workspace's log never speaks of, such as a view counter,
neither reads nor locks the rows; one that sets a recorded column still leaves its row."""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event, text, update
from sqlalchemy.orm import Session

from core.database.database import engine
from core.models.core import BlogPost
from tests.helpers_prd313 import committed_world

UPDATED = "blog_post:updated"


@pytest.fixture
def blog():
    """A post in a committed workspace, and what a session runs against the posts from then on."""
    with committed_world() as world, Session(bind=engine) as db:
        post_id = uuid.uuid4()
        db.add(BlogPost(id=post_id, workspace_id=uuid.UUID(world.workspace), author_name="Ada", title="Old",
                        slug=f"post-{post_id.hex[:8]}", view_count=1))
        db.commit()
        seen = []

        def record(_conn, _cursor, statement, *_args):
            if "blog_posts" in statement:
                seen.append(statement)

        event.listen(engine, "before_cursor_execute", record)
        try:
            yield NS(db=db, id=post_id, seen=seen, log=lambda: world.rows(UPDATED))
        finally:
            event.remove(engine, "before_cursor_execute", record)
            db.rollback()
            db.execute(text("DELETE FROM blog_posts WHERE workspace_id = :id"), {"id": world.workspace})
            db.commit()


def _by_column(db, post_id):
    db.query(BlogPost).filter(BlogPost.id == post_id).update({BlogPost.view_count: BlogPost.view_count + 1})


def _by_name(db, post_id):
    db.query(BlogPost).filter(BlogPost.id == post_id).update({"view_count": 2})


def _by_statement(db, post_id):
    db.execute(update(BlogPost).where(BlogPost.id == post_id).values(view_count=2))


@pytest.mark.parametrize("count_a_view", [_by_column, _by_name, _by_statement])
def test_a_counter_is_one_update_and_nothing_else(blog, count_a_view):
    count_a_view(blog.db, blog.id)
    blog.db.commit()

    (only,) = blog.seen
    assert only.startswith("UPDATE blog_posts")
    assert blog.log() == []
    assert blog.db.query(BlogPost.view_count).filter(BlogPost.id == blog.id).scalar() == 2


@pytest.mark.parametrize("values", [{"title": "New"}, {"view_count": 2, "title": "New"}], ids=["alone", "with-a-counter"])
def test_a_recorded_column_still_leaves_its_row(blog, values):
    blog.db.query(BlogPost).filter(BlogPost.id == blog.id).update(values)
    blog.db.commit()

    (row,) = blog.log()
    assert row.details["changed"] == ["title"]
    assert (row.details["before"], row.details["after"]) == ({"title": "Old"}, {"title": "New"})
