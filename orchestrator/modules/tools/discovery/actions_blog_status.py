"""PRD-299 Wave 4 (blog): the ActionDefinition that changes an existing blog post's status.

Handler: ``handlers_blog_status.set_blog_post_status``. What a server key's call may do: ``blog_status_key_writes``.
"""
from __future__ import annotations

from typing import Any, Dict

from .action_registry import ActionDefinition, ActionRegistry

STATUS_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "post_id": {"type": "string", "description": "The blog post's id (platform_list_blog_posts gives it)."},
        "status": {"type": "string", "enum": ["published", "draft", "archived"],
                   "description": "The status the post moves to."},
    },
    "required": ["post_id", "status"],
}
STATUS_SAYS = (
    "Change an existing blog post's status: 'published' puts it live on the workspace's blog, 'draft' takes it "
    "back to a draft, 'archived' takes it off the blog (an archived post can be returned to draft). To write a new "
    "post use platform_publish_blog_post; to edit one use platform_update_blog_post. Returns {post, status_was, "
    "changed}."
)


def register_blog_status_actions(registry: ActionRegistry) -> None:
    """Register the blog post status change (PRD-299 Wave 4)."""
    registry.register(ActionDefinition(
        name="platform_set_blog_post_status", description=STATUS_SAYS, category="blog",
        parameters=STATUS_PARAMS, permission_level="write", requires_confirmation=False,
        tags=["blog", "publish", "write", "auto"],
        examples=["publish the reviewed draft <post id>", "take the spring post off the blog"],
    ))


__all__ = ["register_blog_status_actions"]
