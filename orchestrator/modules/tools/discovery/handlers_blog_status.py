"""PRD-299 Wave 4 (blog): ``platform_set_blog_post_status`` for PlatformActionExecutor.

It moves a post of the workspace's blog to published, draft or archived with the blog's own functions, the ones
the blog routes call (``BlogService.publish_post``, ``unpublish_post``, ``delete_post``), and answers with the post
as the publish and unpublish routes answer it (``core.services.blog_post_view.read_post_view``). A call naming the
status the post has already changes nothing. What a server key's call may do and reads: ``blog_status_key_writes``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.blog_status_key_writes import (
    ARCHIVED, DRAFT, POST_ID, PUBLISHED, STATUS, a_keys_status_change, status_refusal,
)


def _changes() -> Mapping[str, Callable[[Any, UUID], Any]]:
    """Each status, and the blog's function that moves a post to it."""
    from core.services.blog_service import BlogService

    return {PUBLISHED: BlogService.publish_post, DRAFT: BlogService.unpublish_post, ARCHIVED: BlogService.delete_post}


@a_keys_status_change  # PRD-299 W4: a key's change meets its rule again, and reads the post as a key (blog_status_key_writes)
async def set_blog_post_status(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Move a blog post to ``status``: ``{post, status_was, changed}``."""
    from core.services.blog_post_view import read_post_view
    from core.services.blog_service import BlogService

    refused = status_refusal(db, workspace_id, params)
    if refused:
        return {"success": False, "error": refused}
    svc = BlogService(db, workspace_id)
    post = svc.get_post(UUID(str(params[POST_ID])))
    was, wanted = post.status, params[STATUS]
    if was != wanted:
        _changes()[wanted](svc, post.id)
        post = svc.get_post(post.id)
    view = await read_post_view(svc, post, include_content=False)
    return {"success": True, "post": view, "status_was": was, "changed": was != wanted}


__all__ = ["set_blog_post_status"]
