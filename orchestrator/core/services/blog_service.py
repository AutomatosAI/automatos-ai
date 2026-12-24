"""
Blog Service
=============

CRUD operations for blog posts. Content stored as .md files in
workspace storage (same pattern as ReportService). Metadata stays
in the blog_posts table; the file_path column points to the .md file.

A post with a file keeps only the first ``STUB_CHARS`` of its text in the content
column, so the column is never read as that post's text. A post with no file (one
from before the files, or one whose file could not be written) has all of its text
in the column.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func as sa_func
from sqlalchemy.orm import Session

from core.models.core import BlogPost
from core.services.blog_review import REVIEW_CLEARED, content_sha256, edits_change_the_post
from core.workspace_client import WorkspaceClient

logger = logging.getLogger(__name__)

# How much of a post's text the content column keeps once the text is in its file.
STUB_CHARS = 500

TEXT_UNAVAILABLE = 503
TEXT_UNAVAILABLE_SAID = "The post's text could not be read just now. Try again later."


class PostTextUnavailable(HTTPException):
    """The post's text is in a workspace file that could not be read, so nothing was done with it.
    An HTTP refusal: a route that lets it through answers a 503 that says so."""

    def __init__(self) -> None:
        super().__init__(status_code=TEXT_UNAVAILABLE, detail=TEXT_UNAVAILABLE_SAID)


def _slugify(text: str) -> str:
    """Convert text to URL-safe kebab-case slug."""
    slug = text.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug[:480]


def _reading_time(content: str) -> int:
    """Estimate reading time in minutes (200 wpm, minimum 1)."""
    word_count = len(content.split())
    return max(1, math.ceil(word_count / 200))


def _unique_slug(db: Session, workspace_id: UUID, base_slug: str, exclude_id: UUID | None = None) -> str:
    """Return a slug unique within the workspace, appending -2, -3, etc. if needed."""
    slug = base_slug
    suffix = 1
    while True:
        query = db.query(BlogPost.id).filter(
            BlogPost.workspace_id == workspace_id,
            BlogPost.slug == slug,
        )
        if exclude_id:
            query = query.filter(BlogPost.id != exclude_id)
        if query.first() is None:
            return slug
        suffix += 1
        slug = f"{base_slug}-{suffix}"


def _content_file_path(slug: str) -> str:
    """Workspace-relative path for blog content files."""
    return f"content/blog/{slug}.md"


class BlogService:
    """Workspace-scoped blog post CRUD with workspace file storage."""

    def __init__(self, db: Session, workspace_id: UUID):
        self.db = db
        self.workspace_id = workspace_id

    def _ws_client(self) -> WorkspaceClient:
        return WorkspaceClient(str(self.workspace_id))

    # ------------------------------------------------------------------
    # Content I/O (workspace files)
    # ------------------------------------------------------------------
    async def _write_content(self, file_path: str, content: str) -> bool:
        """Write markdown content to workspace file. Returns True on success."""
        result = await self._ws_client().write_file(file_path, content)
        if not result.get("success", False):
            logger.error(
                "[BlogService] Failed to write %s: %s",
                file_path, result.get("error", "unknown"),
            )
            return False
        return True

    async def get_content(self, post: BlogPost) -> str | None:
        """A post's full markdown, or ``None`` when its workspace file could not be read.

        ``None`` is never an empty post: the column holds only the start of a text
        that is in a file, and a caller that took it for the whole text would show,
        or save, a post cut short. A post with no file is read from the column.
        """
        if not post.file_path:
            return post.content or ""
        result = await self._ws_client().read_file(post.file_path)
        if result.get("success"):
            return result.get("content", "")
        logger.warning(
            "[BlogService] Failed to read %s: %s",
            post.file_path, result.get("error", "unknown"),
        )
        return None

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------
    async def create_post(
        self,
        title: str,
        content: str,
        author_name: str,
        author_agent_id: int | None = None,
        excerpt: str | None = None,
        cover_image_url: str | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
        status: str = "draft",
        seo_title: str | None = None,
        seo_description: str | None = None,
    ) -> BlogPost:
        slug = _unique_slug(self.db, self.workspace_id, _slugify(title))
        if not excerpt:
            excerpt = content[:300].strip()

        file_path = _content_file_path(slug)
        now = datetime.now(timezone.utc) if status == "published" else None

        # Write .md to workspace
        wrote = await self._write_content(file_path, content)

        post = BlogPost(
            workspace_id=self.workspace_id,
            author_agent_id=author_agent_id,
            author_name=author_name,
            title=title,
            slug=slug,
            excerpt=excerpt,
            content=content[:STUB_CHARS] if wrote else content,
            file_path=file_path if wrote else None,
            cover_image_url=cover_image_url,
            tags=tags or [],
            category=category,
            status=status,
            published_at=now,
            reading_time_minutes=_reading_time(content),
            seo_title=seo_title,
            seo_description=seo_description,
        )
        self.db.add(post)
        self.db.commit()
        self.db.refresh(post)
        return post

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def get_post(self, post_id: UUID) -> BlogPost | None:
        return self.db.query(BlogPost).filter(
            BlogPost.id == post_id,
            BlogPost.workspace_id == self.workspace_id,
        ).first()

    def get_post_by_slug(self, slug: str) -> BlogPost | None:
        return self.db.query(BlogPost).filter(
            BlogPost.slug == slug,
            BlogPost.workspace_id == self.workspace_id,
        ).first()

    def list_posts(
        self,
        status: str | None = None,
        category: str | None = None,
        tag: str | None = None,
        page: int = 1,
        per_page: int = 10,
    ) -> dict[str, Any]:
        query = self.db.query(BlogPost).filter(
            BlogPost.workspace_id == self.workspace_id,
        )
        if status:
            query = query.filter(BlogPost.status == status)
        if category:
            query = query.filter(BlogPost.category == category)
        if tag:
            query = query.filter(BlogPost.tags.any(tag))

        total = query.count()
        posts = (
            query
            .order_by(BlogPost.created_at.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all()
        )
        return {
            "posts": posts,
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": max(1, math.ceil(total / per_page)),
        }

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    async def update_post(self, post_id: UUID, **kwargs: Any) -> BlogPost | None:
        post = self.get_post(post_id)
        if not post:
            return None

        kwargs = await self._clear_review_on_edit(post, kwargs)  # PRD-264 EUAI-08b

        if "content" in kwargs:
            kwargs["content"] = await self._store_text(post, kwargs["content"])

        for key, value in kwargs.items():
            if hasattr(post, key):
                setattr(post, key, value)

        if "title" in kwargs and post.status == "draft":
            new_slug = _unique_slug(
                self.db, self.workspace_id, _slugify(post.title), exclude_id=post.id
            )
            if new_slug != post.slug and await self._text_follows_slug(post, new_slug):
                post.slug = new_slug

        self.db.commit()
        self.db.refresh(post)
        return post

    async def _store_text(self, post: BlogPost, text: str) -> str:
        """Write a post's new text to its file; returns what the content column keeps.

        When the file cannot be written the column keeps the whole text and the post
        lets go of its file, as in ``create_post``: the edit is saved, and readers do
        not go on seeing the old file.
        """
        file_path = post.file_path or _content_file_path(post.slug)
        wrote = await self._write_content(file_path, text)
        post.file_path = file_path if wrote else None
        post.reading_time_minutes = _reading_time(text)
        return text[:STUB_CHARS] if wrote else text

    async def _text_follows_slug(self, post: BlogPost, new_slug: str) -> bool:
        """Move a post's text to ``new_slug``'s file; False when the post must keep its slug.

        A post whose text cannot be read or written now keeps its slug and its file. If
        the slug changed without them, a later post could take the old slug and write
        over the file this post still reads.
        """
        content = await self.get_content(post)
        if content is None:
            return False
        new_file_path = _content_file_path(new_slug)
        if content and await self._write_content(new_file_path, content):
            post.file_path = new_file_path
            return True
        return not (content and post.file_path)

    async def _clear_review_on_edit(self, post: BlogPost, updates: dict[str, Any]) -> dict[str, Any]:
        """``updates``, plus the cleared review when they change the post (PRD-264 EUAI-08b).

        A review covers the text as it was reviewed (``core.services.blog_review``).
        """
        current_content = await self.get_content(post) if "content" in updates else None
        if edits_change_the_post(post, updates, current_content):
            return {**updates, **REVIEW_CLEARED}
        return dict(updates)

    # ------------------------------------------------------------------
    # Editorial review (PRD-264 EUAI-08b)
    # ------------------------------------------------------------------
    async def mark_reviewed(self, post_id: UUID, reviewer: str) -> BlogPost | None:
        """Record that ``reviewer`` reviewed this workspace's post and took editorial responsibility.

        Records who, when, and the SHA-256 of the post's text as it is now: the post
        reads ``ai_generated: false`` only while its text still hashes to that value
        (an agent can rewrite the workspace file without ``update_post``), and until
        an edit clears the review. Another workspace's post is not found (``get_post``
        is workspace-scoped): ``None``. Raises :class:`PostTextUnavailable` when the text
        cannot be read now: a review of a text nobody could read covers nothing.
        """
        post = self.get_post(post_id)
        if not post:
            return None
        content = await self.get_content(post)
        if content is None:
            raise PostTextUnavailable()
        post.reviewed_content_sha256 = content_sha256(content)
        post.reviewed_by_user_id = reviewer
        post.reviewed_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(post)
        return post

    # ------------------------------------------------------------------
    # Publish / Unpublish
    # ------------------------------------------------------------------
    def publish_post(self, post_id: UUID) -> BlogPost | None:
        post = self.get_post(post_id)
        if not post:
            return None
        post.status = "published"
        post.published_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(post)
        return post

    def unpublish_post(self, post_id: UUID) -> BlogPost | None:
        post = self.get_post(post_id)
        if not post:
            return None
        post.status = "draft"
        post.published_at = None
        self.db.commit()
        self.db.refresh(post)
        return post

    # ------------------------------------------------------------------
    # Delete (soft)
    # ------------------------------------------------------------------
    def delete_post(self, post_id: UUID) -> bool:
        post = self.get_post(post_id)
        if not post:
            return False
        post.status = "archived"
        self.db.commit()
        return True

    # ------------------------------------------------------------------
    # View counting
    # ------------------------------------------------------------------
    def increment_views(self, post_id: UUID) -> None:
        self.db.query(BlogPost).filter(
            BlogPost.id == post_id,
            BlogPost.workspace_id == self.workspace_id,
        ).update({BlogPost.view_count: BlogPost.view_count + 1})
        self.db.commit()

    # ------------------------------------------------------------------
    # Aggregations (for public API)
    # ------------------------------------------------------------------
    def get_categories(self) -> list[dict[str, Any]]:
        rows = (
            self.db.query(BlogPost.category, sa_func.count(BlogPost.id))
            .filter(
                BlogPost.workspace_id == self.workspace_id,
                BlogPost.status == "published",
                BlogPost.category.isnot(None),
            )
            .group_by(BlogPost.category)
            .all()
        )
        return [{"category": cat, "count": cnt} for cat, cnt in rows]

    def get_tags(self) -> list[dict[str, Any]]:
        rows = (
            self.db.query(
                sa_func.unnest(BlogPost.tags).label("tag"),
                sa_func.count(BlogPost.id),
            )
            .filter(
                BlogPost.workspace_id == self.workspace_id,
                BlogPost.status == "published",
            )
            .group_by("tag")
            .all()
        )
        return [{"tag": tag, "count": cnt} for tag, cnt in rows]
