"""PRD-299 Wave 3 (blog): what a server key holding blog:write does with the workspace's blog.

The owner's decision: a draft is free; what goes live, changes a post already public, or pays per call
waits for a person (PRD section 5.5). On a server key's turn:

- **platform_publish_blog_post** saves a draft on the call. A call that puts the post live
  (``handlers_blog.goes_live``) waits for a person (``key_waits``), and the person's yes publishes it once.
  The post's author is the key by its name (``key_asks.the_asking_key``), never "AI Agent" and never a
  parameter.
- **platform_update_blog_post** changes a draft on the call. A change to a post that is published,
  scheduled or archived waits for a person (``key_waits``: only a draft runs on the call). A post that is
  not the workspace's answers as not found, and nobody is asked.
- **platform_generate_cover_image** waits for a person on every call (``WAITS_FOR_A_PERSON``: the image
  model is paid per call). Its ``post_id``, when given, names a post of the workspace; its aspect is one the
  handler takes; its prompt is at most ``PROMPT_MAX_CHARS``. An image a key's call made is recorded as the
  key's (``made_by_the_key``), and a failure reads to the key as one fixed sentence.
- **platform_create_blog_post** runs on the call: it starts a Mission recorded as the key's whose plan waits
  for a person, by the same rule and record as wave 2's ``platform_create_mission``
  (``mission_key_writes.a_keys_mission_write``; ``services.mission_key_record``). Its topic and category
  are bounded, its topic keeps no claim that the owner said it, and a failure reads as one fixed sentence.

A ``cover_image_url`` in a key's publish or change is one of this install's own image store addresses (what
``platform_generate_cover_image`` answers) of an image the workspace holds, looked up
(``held_by_the_workspace``), or it is refused by name.

``key_rule`` is each waiting action's rule before any ask (``key_pre_ask.RULE_HOMES``); the handler keeps
the same rule for the run after the yes. ``key_waits`` is the gate's judge of a call that waits only when it
says so (``key_waits.WHEN_HOMES``). Every other turn runs each handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PUBLISH = "platform_publish_blog_post"
UPDATE = "platform_update_blog_post"
COVER = "platform_generate_cover_image"
CREATE = "platform_create_blog_post"
DRAFT = "draft"
COVER_URL = "cover_image_url"
# The fields platform_update_blog_post changes (handlers_blog.update_blog_post).
UPDATABLE = ("title", "content", "excerpt", "tags", "category", COVER_URL, "seo_title", "seo_description")
# What a caller's params never decide on a key's turn: the agent a post or an image is recorded under.
SERVER_SET = ("_agent_id", "_agent_name")
AGENT_NAME = "_agent_name"
MADE_BY = "made_by"

PROMPT_MAX_CHARS = 2_000
TOPIC_MAX_CHARS = 1_000
CATEGORY_MAX_CHARS = 100  # blog_posts.category
UNNAMED_AUTHOR = "Server key"  # a key whose name cannot be read

# handlers_blog's own words, so the rule before the ask and the handler answer alike.
POST_NOT_FOUND = "Post not found"
POST_ID_REQUIRED = "post_id is required"
TITLE_AND_CONTENT = "title and content are required"
NO_FIELDS = "No fields to update"
PROMPT_REQUIRED = "prompt is required"
NOT_OURS = ("cover_image_url is not one of this install's own images: a server key sets a post's cover only to "
            "an image platform_generate_cover_image made here. Nothing was changed.")
PROMPT_TOO_LONG = f"prompt is longer than a server key may send ({PROMPT_MAX_CHARS:,} characters). Nothing was made."
TOPIC_REQUIRED = "topic is required"
TOPIC_TOO_LONG = f"topic is longer than a server key may send ({TOPIC_MAX_CHARS:,} characters). Nothing was created."
CATEGORY_TOO_LONG = (f"category is longer than a server key may send ({CATEGORY_MAX_CHARS} characters). "
                     "Nothing was created.")
RULE_UNREAD = "The blog could not be read just now, so nothing was asked or changed. Try again later."
IMAGE_NOT_MADE = "The image could not be made just now, so nothing was changed. Try again later."
MISSION_NOT_MADE = "The blog post's Mission could not be created just now. Try again later."
MISSION_FAILED_PREFIX = "Failed to create blog mission"  # handlers_blog.create_blog_post_from_topic's failure
PLAN_WAITS = " A server key started it, so its plan waits for a person's approval in Studio before any of it runs."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _post(db: Session, workspace_id: Any, post_id: Any) -> Any:
    """The workspace's blog post ``post_id`` names, or None (another workspace's, or no id, alike)."""
    from core.models.core import BlogPost

    try:
        key = post_id if isinstance(post_id, UUID) else UUID(str(post_id))
    except (TypeError, ValueError, AttributeError):
        return None
    return (db.query(BlogPost)
            .filter(BlogPost.id == key, BlogPost.workspace_id == UUID(str(workspace_id))).first())


def an_image_of_this_install(url: Any) -> bool:
    """``url`` is an address ``platform_generate_cover_image`` answers: this install's image route and an
    image id as the image store mints it."""
    from modules.tools.discovery.handlers_blog import _image_url

    if not isinstance(url, str):
        return False
    image_id = url.rsplit("/", 1)[-1]
    try:
        minted = str(UUID(image_id)) == image_id
    except ValueError:
        return False
    return minted and _image_url(image_id) == url


_HELD_AS_A_DELIVERABLE = text(
    "SELECT 1 FROM deliverables WHERE workspace_id = CAST(:w AS uuid) AND deleted_at IS NULL "
    "AND (extra->>'image_id' = :image_id OR preview_url = :path) LIMIT 1"
)


def held_by_the_workspace(db: Session, workspace_id: Any, url: str) -> bool:
    """Whether the workspace holds the image ``url`` names, looked up: an image Deliverable of its own (what
    ``platform_generate_cover_image`` registers without a post), or the cover of one of its own blog posts
    (what it attaches with one). Another workspace's image is not held."""
    from core.models.core import BlogPost
    from core.services.image_store import generated_image_path

    image_id = url.rsplit("/", 1)[-1]
    ws = UUID(str(workspace_id))
    found = db.execute(_HELD_AS_A_DELIVERABLE, {"w": str(ws), "image_id": image_id,
                                                "path": generated_image_path(image_id)}).first()
    if found is not None:
        return True
    cover = db.query(BlogPost.id).filter(BlogPost.workspace_id == ws, BlogPost.cover_image_url == url).first()
    return cover is not None


def _cover_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """A cover address a key may not set: any that is not one of this install's images the workspace holds."""
    url = params.get(COVER_URL)
    if url is None:
        return None
    return None if an_image_of_this_install(url) and held_by_the_workspace(db, workspace_id, url) else NOT_OURS


def _content_refused(content: Any) -> Optional[str]:
    from modules.tools.discovery.handlers_blog import _validate_content

    return _validate_content(content) if content is not None else None


def _publish_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    if not params.get("title") or not params.get("content"):
        return TITLE_AND_CONTENT
    return _content_refused(params.get("content")) or _cover_refused(db, workspace_id, params)


def _update_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    if not params.get("post_id"):
        return POST_ID_REQUIRED
    if _post(db, workspace_id, params.get("post_id")) is None:
        return POST_NOT_FOUND
    if not any(params.get(field) is not None for field in UPDATABLE):
        return NO_FIELDS
    return _content_refused(params.get("content")) or _cover_refused(db, workspace_id, params)


def _prompt_refused(prompt: Any) -> Optional[str]:
    said = prompt.strip() if isinstance(prompt, str) else ""
    if not said:
        return PROMPT_REQUIRED
    return PROMPT_TOO_LONG if len(said) > PROMPT_MAX_CHARS else None


def _image_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    from modules.tools.discovery.handlers_blog import COVER_ASPECT_RATIO, IMAGE_ASPECT_RATIOS

    refused = _prompt_refused(params.get("prompt"))
    if refused:
        return refused
    aspect = params.get("aspect_ratio") or COVER_ASPECT_RATIO
    if aspect not in IMAGE_ASPECT_RATIOS:
        return f"aspect_ratio must be one of {', '.join(IMAGE_ASPECT_RATIOS)}"
    if not params.get("post_id"):
        return None
    if aspect != COVER_ASPECT_RATIO:
        return f"A blog cover is {COVER_ASPECT_RATIO}; leave out aspect_ratio or post_id"
    return POST_NOT_FOUND if _post(db, workspace_id, params.get("post_id")) is None else None


_RULES: Dict[str, Callable[[Session, Any, Dict[str, Any]], Optional[str]]] = {
    PUBLISH: _publish_refused, UPDATE: _update_refused, COVER: _image_refused,
}


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The blog's rule for a key's call before any ask (``key_pre_ask``): None when the call may go on, or
    the refusal that is its answer. A blog that cannot be read refuses (logged): nothing is asked about a
    call that was not judged."""
    rule = _RULES.get(action)
    if rule is None:
        return None
    try:
        said = await run_in_threadpool(rule, db, workspace_id, params if isinstance(params, dict) else {})
    except Exception:  # noqa: BLE001 — logged; fails closed with a plain sentence
        logger.exception("[blog] the rule for a server key's %s could not read the blog", action)
        said = RULE_UNREAD
    return _failed(said) if said else None


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person (``key_waits.this_call_waits`` asks only on a key's turn): a
    publish that puts the post live; a change to a post of the workspace that is not a draft (published or
    scheduled: public or about to be; archived: a person's to bring back). A draft runs on the call, and so
    does a change naming no post of the workspace (its rule answers it as not found)."""
    from modules.tools.discovery.handlers_blog import goes_live

    if action == PUBLISH:
        return goes_live(params)
    if action == UPDATE:
        post = _post(db, workspace_id, params.get("post_id"))
        return post is not None and post.status != DRAFT
    return True


def _key_name(db: Session, workspace_id: Any) -> str:
    """The asking key's name, as its row holds it; ``UNNAMED_AUTHOR`` when it cannot be read."""
    from modules.tools.execution.key_asks import the_asking_key

    asker = the_asking_key(db, workspace_id)
    return (asker.name if asker is not None else None) or UNNAMED_AUTHOR


def _as_the_keys_call(db: Session, workspace_id: Any, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """The key's call as its handler gets it (a new dict): no agent named, and a post's author the key."""
    sent = {key: value for key, value in params.items() if key not in SERVER_SET}
    return {**sent, AGENT_NAME: _key_name(db, workspace_id)} if action == PUBLISH else sent


def _as_the_key_is_told(action: str, out: Any) -> Any:
    """A failed image as a key reads it: one fixed sentence (the model's or the store's words are logged)."""
    if action != COVER or not isinstance(out, dict) or out.get("success"):
        return out
    logger.warning("[blog] a server key's image was not made: %s", out.get("error"))
    return _failed(IMAGE_NOT_MADE)


def a_keys_blog_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap a blog write's handler: on a server key's turn the call meets ``key_rule`` again (the run after a
    person's yes included), names no agent, and a post it creates is authored by the key. Any other turn
    runs the handler as it is."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _server_key_turn():
                return await handler(db, workspace_id, params)
            given = dict(params or {})
            refusal = await key_rule(db, workspace_id, action, given)
            if refusal is not None:
                return refusal
            sent = await run_in_threadpool(_as_the_keys_call, db, workspace_id, action, given)
            return _as_the_key_is_told(action, await handler(db, workspace_id, sent))
        return wrapped
    return decorate


def _mission_refused(params: Dict[str, Any]) -> Optional[str]:
    topic = params.get("topic")
    if not isinstance(topic, str) or not topic.strip():
        return TOPIC_REQUIRED
    if len(topic) > TOPIC_MAX_CHARS:
        return TOPIC_TOO_LONG
    category = params.get("category")
    if category is not None and (not isinstance(category, str) or len(category) > CATEGORY_MAX_CHARS):
        return CATEGORY_TOO_LONG
    return None


def _mission_told(out: Any) -> Any:
    """The blog Mission's answer as a key reads it: a failure as one fixed sentence (logged), a success
    saying its plan waits for a person."""
    if not isinstance(out, dict):
        return out
    error = out.get("error")
    if not out.get("success"):
        if isinstance(error, str) and error.startswith(MISSION_FAILED_PREFIX):
            logger.error("[blog] a server key's blog Mission failed: %s", error)
            return {**out, "error": MISSION_NOT_MADE}
        return out
    return {**out, "message": f"{out.get('message', '')}{PLAN_WAITS}"}


def a_keys_blog_mission(handler: Handler) -> Handler:
    """Wrap ``create_blog_post_from_topic`` (outside wave 2's Mission rule): on a server key's turn its
    topic and category are bounded, its topic keeps no claim that the owner said it, and its answer is read
    as a key reads it. Any other turn runs the handler as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _server_key_turn():
            return await handler(db, workspace_id, params)
        from modules.tools.discovery.said_instructions import without_unsaid_attributions

        given = {key: value for key, value in dict(params or {}).items() if key not in SERVER_SET}
        refused = _mission_refused(given)
        if refused:
            return _failed(refused)
        sent = {**given, "topic": without_unsaid_attributions(given["topic"], ())}
        return _mission_told(await handler(db, workspace_id, sent))
    return wrapped


def made_by_the_key() -> Dict[str, str]:
    """What an image's Deliverable records of a server key's call (``made_by``: its ``sdk:<key id>``);
    empty on every other turn."""
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    return {MADE_BY: principal} if principal else {}


__all__ = ["CATEGORY_MAX_CHARS", "CATEGORY_TOO_LONG", "IMAGE_NOT_MADE", "MISSION_NOT_MADE", "NOT_OURS", "NO_FIELDS",
           "PLAN_WAITS", "POST_ID_REQUIRED", "POST_NOT_FOUND", "PROMPT_MAX_CHARS", "PROMPT_TOO_LONG", "RULE_UNREAD",
           "TITLE_AND_CONTENT", "TOPIC_MAX_CHARS", "TOPIC_REQUIRED", "TOPIC_TOO_LONG", "UNNAMED_AUTHOR",
           "a_keys_blog_mission", "a_keys_blog_write", "an_image_of_this_install", "held_by_the_workspace", "key_rule",
           "key_waits", "made_by_the_key"]
