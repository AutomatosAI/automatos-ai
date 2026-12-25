"""A blog post's text is never taken from the start of it that the row keeps.

A post's text is in a workspace file and its row keeps the first 500 characters. When the file cannot
be read or written:

* reading says so, and never answers those 500 characters as the post, nor an empty one;
* a rename moves nothing and writes nothing: the slug, the file and the text stay as they were;
* an edit whose file cannot be written is kept whole in the row, and that is what readers get;
* a review is not recorded over a text nobody could read, and the person marking it is told.

And ``platform_create_blog_post``'s placeholder check takes "todo" as the ordinary word it is.
"""
from __future__ import annotations

import asyncio
import operator

import pytest
from fastapi import HTTPException

from tests.test_prd264_euai08b_blog_review import WS, _ctx, _mark, _post, _WorkspaceFiles

FILE = "content/blog/harbour-blend.md"
FULL = "Roasted on Thursday and rested for a week. " * 40
EDITED = "Roasted on Friday, and rested for ten days. " * 40


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *criteria):
        def holds(row, criterion):
            assert criterion.operator in (operator.eq, operator.ne), criterion
            return criterion.operator(getattr(row, criterion.left.name), criterion.right.value)

        return _Rows([row for row in self.rows if all(holds(row, c) for c in criteria)])

    def first(self):
        return self.rows[0] if self.rows else None


class _Db:
    def __init__(self, *rows):
        self.rows = list(rows)

    def query(self, _model):
        return _Rows(self.rows)

    def commit(self):
        return None

    def refresh(self, _row):
        return None


class _Files(_WorkspaceFiles):
    """The workspace's files; reading or writing can be made to fail as an unreachable worker does."""

    readable = writable = True

    async def read_file(self, path):
        return await super().read_file(path) if self.readable else {"success": False, "error": "worker unreachable"}

    async def write_file(self, path, content):
        return await super().write_file(path, content) if self.writable else {"success": False, "error": "disk full"}


@pytest.fixture
def files(monkeypatch):
    from core.services import blog_service

    monkeypatch.setattr(_Files, "files", {FILE: FULL})
    monkeypatch.setattr(blog_service, "WorkspaceClient", _Files)
    return _Files


def _draft():
    return _post(status="draft", file_path=FILE, content=FULL[:500])


def _service(post):
    from core.services.blog_service import BlogService

    return BlogService(_Db(post), WS)


def test_an_unreadable_file_is_said_and_never_answered_as_the_start_of_the_post(files, monkeypatch):
    from modules.tools.discovery.handlers_blog import POST_TEXT_UNREAD, get_blog_post

    post = _draft()
    assert asyncio.run(_service(post).get_content(post)) == FULL
    monkeypatch.setattr(files, "readable", False)

    assert asyncio.run(_service(post).get_content(post)) is None
    answer = asyncio.run(get_blog_post(_Db(post), WS, {"post_id": str(post.id)}))
    assert answer == {"success": False, "error": POST_TEXT_UNREAD}


def test_neither_blog_api_answers_a_post_it_could_not_read(files, monkeypatch):
    import api.blog as blog
    import api.widgets.blog as widget_blog
    from core.services.blog_service import BlogService

    post = _post(status="published", file_path=FILE, content=FULL[:500])
    counted = []
    monkeypatch.setattr(BlogService, "increment_views", lambda _self, post_id: counted.append(post_id))
    monkeypatch.setattr(files, "readable", False)

    with pytest.raises(HTTPException) as public:
        asyncio.run(widget_blog.get_published_post(post.slug, workspace_id=WS, db=_Db(post)))
    with pytest.raises(HTTPException) as dashboard:
        asyncio.run(blog.get_post(post.id, db=_Db(post), ctx=_ctx()))

    assert (public.value.status_code, dashboard.value.status_code, counted) == (503, 503, [])


def test_a_post_with_no_file_is_read_from_its_row(files):
    post = _post(file_path=None, content=FULL)
    assert asyncio.run(_service(post).get_content(post)) == FULL


def test_a_rename_moves_the_whole_text(files):
    post = _draft()
    asyncio.run(_service(post).update_post(post.id, title="Autumn blend"))
    assert (post.slug, post.file_path) == ("autumn-blend", "content/blog/autumn-blend.md")
    assert files.files[post.file_path] == FULL


@pytest.mark.parametrize("fails", ["readable", "writable"])
def test_a_rename_that_cannot_move_the_text_leaves_the_text_where_it_is(files, monkeypatch, fails):
    post = _draft()
    monkeypatch.setattr(files, fails, False)

    asyncio.run(_service(post).update_post(post.id, title="Autumn blend"))

    assert post.title == "Autumn blend"
    assert (post.slug, post.file_path) == ("harbour-blend", FILE)
    assert files.files == {FILE: FULL}


def test_an_edit_whose_file_cannot_be_written_is_kept_whole_and_read_back(files, monkeypatch):
    post = _draft()
    monkeypatch.setattr(files, "writable", False)

    asyncio.run(_service(post).update_post(post.id, content=EDITED))

    assert post.content == EDITED and post.file_path is None
    assert asyncio.run(_service(post).get_content(post)) == EDITED


def test_a_review_is_not_recorded_over_a_text_nobody_could_read(files, monkeypatch):
    post = _draft()
    monkeypatch.setattr(files, "readable", False)
    with pytest.raises(HTTPException) as refused:
        _mark(post.id, _Db(post), _ctx())
    assert refused.value.status_code == 503 and "could not be read" in refused.value.detail
    assert post.reviewed_at is None and post.reviewed_content_sha256 is None


@pytest.mark.parametrize("words, refused", [
    ("Start the day with a todo list.", False),
    ("Lo publicamos todo en nuestra web.", False),
    ("TODO: write this part.", True),
    ("The date is TBD.", True),
    ("Lorem ipsum dolor sit amet.", True),
])
def test_todo_is_an_ordinary_word_unless_it_is_written_as_a_marker(words, refused):
    from modules.tools.discovery.handlers_blog import _validate_content

    assert (_validate_content(f"{FULL}\n\n{words}") is not None) is refused
