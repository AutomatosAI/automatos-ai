"""PRD-299 Wave 4 (blog): what ``platform_set_blog_post_status`` changes, and what a server key holding
``blog:write`` reads of it.

The action moves an existing post of the workspace's blog to ``published`` (it goes live), ``draft`` (a published
post is taken down) or ``archived`` (the blog routes' delete: off the blog, and back to draft when wanted), with the
blog's own functions (``BlogService.publish_post``, ``unpublish_post``, ``delete_post``).

On every turn the call names a post of the workspace (``status_refusal``; another workspace's post answers as not
found) and a status from ``STATUSES``. On a server key's turn:

- a call that changes the post's status waits for a person (``WAITS_WHEN_ITS_CALL_SAYS``; ``key_waits``): it puts a
  post live, takes one down, or archives one. A call naming the status the post already has changes nothing, and
  is answered on the call;
- nobody is asked about a call ``key_rule`` refuses (``key_pre_ask``), and the handler meets the rule again on the
  run after the yes;
- the answer gives the post as ``platform_get_blog_post`` gives a key: its id, title, slug, status, dates, tags,
  category and ``ai_generated`` (``KEY_POST_FIELDS``), never who wrote or reviewed it. The blog keeps no record of
  who changed a status, so the tool log and the approval name the key.

The card (``card_targets``, on every turn) names the post by its stored title and id, and the status from and to.
Every other turn runs the handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

SET_STATUS = "platform_set_blog_post_status"
POST_ID, STATUS = "post_id", "status"
PUBLISHED, DRAFT, ARCHIVED = "published", "draft", "archived"
STATUSES = (PUBLISHED, DRAFT, ARCHIVED)
POST = "post"
KEY_POST_FIELDS = ("id", "title", "slug", "status", "published_at", "scheduled_for", "created_at", "updated_at",
                   "tags", "category", "ai_generated")
STATUS_ONE_OF = f"status must be one of {', '.join(STATUSES)}. Nothing was changed."
RULE_UNREAD = "The blog could not be read just now, so nothing was asked or changed. Try again later."
POST_NOUN = "blog post"
STATUS_CALLED = "status {was} → {to}"
SHOWN = 40  # characters of a status the call names, on the card


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def the_post(db: Any, workspace_id: Any, post_id: Any) -> Any:
    """The workspace's blog post ``post_id`` names, or None (another workspace's, or no id, alike)."""
    from modules.tools.discovery.blog_key_writes import _post

    return _post(db, workspace_id, post_id)


def status_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why the call is refused on any turn, in the blog handlers' own words, or None."""
    from modules.tools.discovery.blog_key_writes import POST_ID_REQUIRED, POST_NOT_FOUND

    if not params.get(POST_ID):
        return POST_ID_REQUIRED
    if params.get(STATUS) not in STATUSES:
        return STATUS_ONE_OF
    return POST_NOT_FOUND if the_post(db, workspace_id, params.get(POST_ID)) is None else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call meets before anyone is asked, and again before it runs: None when it may go on,
    otherwise its refusal. A blog that cannot be read refuses (logged)."""
    if action != SET_STATUS:
        return _failed(RULE_UNREAD)
    try:
        said = await run_in_threadpool(status_refusal, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed with a plain sentence
        logger.exception("[blog-status] the rule for a server key's status change could not read the blog")
        said = RULE_UNREAD
    return _failed(said) if said else None


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person: one that changes the post's status. A call naming the status the
    post has already, or one its rule refuses (it answers on the call), does not."""
    if action != SET_STATUS or params.get(STATUS) not in STATUSES:
        return False
    post = the_post(db, workspace_id, params.get(POST_ID))
    return post is not None and post.status != params.get(STATUS)


def card_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Targets:
    """``(found, missing)`` the card of a status change names: the post by its stored title and id, and the
    status from and to. A post that is not the workspace's is missing, and nothing is asked about it."""
    if action != SET_STATUS or not isinstance(params, dict):
        return [], []
    from modules.tools.discovery.blog_key_writes import POST_NOT_FOUND
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    post = the_post(db, workspace_id, params.get(POST_ID))
    if post is None:
        return [], [Target(POST_ID, params.get(POST_ID), POST_NOUN, why=POST_NOT_FOUND)]
    title = str(post.title)[:NAME_CHARS] if post.title is not None else None
    to = str(params.get(STATUS))[:SHOWN]
    return [Target(POST_ID, str(post.id), POST_NOUN, title, f"{POST_NOUN} {post.id}"),
            Target(STATUS, to, STATUS, label=STATUS_CALLED.format(was=post.status, to=to))], []


def post_as_a_key_reads_it(answer: Any) -> Any:
    """The handler's answer as a server key reads it: the post by ``KEY_POST_FIELDS``; any other turn's, as it is."""
    if not _on_a_keys_turn() or not isinstance(answer, Mapping) or not isinstance(answer.get(POST), Mapping):
        return answer
    post = answer[POST]
    return {**answer, POST: {field: post[field] for field in KEY_POST_FIELDS if field in post}}


def a_keys_status_change(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn the call meets ``key_rule`` again (the run after a person's yes
    included) and its answer is read by ``post_as_a_key_reads_it``. Any other turn runs the handler as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _on_a_keys_turn():
            return await handler(db, workspace_id, params)
        refusal = await key_rule(db, workspace_id, SET_STATUS, dict(params or {}))
        if refusal is not None:
            return refusal
        return post_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["KEY_POST_FIELDS", "RULE_UNREAD", "STATUSES", "STATUS_ONE_OF", "a_keys_status_change", "card_targets",
           "key_rule", "key_waits", "post_as_a_key_reads_it", "status_refusal", "the_post"]
