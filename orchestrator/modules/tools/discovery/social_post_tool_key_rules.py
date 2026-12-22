"""PRD-299 Wave 4 (socials): what a server key holding socials:write may do with a post's photo spot and its delete.

- **platform_set_social_post_photo** fills a photo spot of a post's template with a Library picture. A key does it
  only while the post is one a key changes (``social_key_writes.KEY_EDITS``: a draft, one waiting for approval, one
  sent back): any other is refused with ``NOT_EDITABLE``'s sentence and nothing is copied. The picture is one of
  the workspace's Deliverables, so a key that does not also hold ``deliverables:read`` is refused by name
  (``NO_DELIVERABLES``). Every other turn follows the route: a photo spot is a render setting, so an approval
  stands. Nothing waits: the picture is the workspace's own and nothing is spent or sent.
- **platform_delete_social_post** cannot be undone, so the registry asks a person first (W3). Before anybody is
  asked, a key's call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``): the post is named in the
  key's workspace (``social_post_ref.post_named``: another workspace's answers as not found), Socials is on, and
  the post may be deleted now (``services.socials_post_delete.refusal``: one that went out, renders or publishes
  stays). A call the rule refuses is answered with its sentence and nobody is asked. The handler checks the same
  again on the run after the yes.
- **The delete's card** names the post by its title and status and says its files leave Deliverables
  (``card_targets``, read by ``subject_targets.resolve_targets`` on every turn): a post that is not there, or not
  the caller's workspace's, is never asked about.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

DELETE = "platform_delete_social_post"
POST_ID = "post_id"
POST_NOUN = "Socials post"
NO_DELIVERABLES = ("A photo spot takes a picture from the workspace's Deliverables, and this key does not read them "
                   "(deliverables:read). Nothing was changed.")
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or deleted. Try again."
CARD_LABEL = "Socials post, {status}: it is deleted, and the files it made leave Deliverables"
TITLE_CHARS = 80  # subject_targets.NAME_CHARS


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def photo_refused_to_a_key(post: Any) -> Optional[str]:
    """On a server key's turn, why the key may not set the post's photo spot: it does not read Deliverables, or the
    post is in a status a key does not change; None otherwise, and on every other turn."""
    from core.auth.scopes import DELIVERABLES_READ
    from core.security.surface import key_reads, server_key_turn
    from modules.tools.discovery.social_key_writes import KEY_EDITS, NOT_EDITABLE

    if not server_key_turn():
        return None
    if not key_reads(DELIVERABLES_READ):
        return NO_DELIVERABLES
    return None if post.status in KEY_EDITS else NOT_EDITABLE.format(status=post.status)


def deletable(db: Any, workspace_id: Any, ref: Any) -> Tuple[Optional[Any], Optional[str]]:
    """(the post ``ref`` names, None) when it may be deleted now, or (None, why not): Socials off, a post not in
    the workspace, or one that went out, renders or publishes."""
    from modules.tools.discovery.social_post_ref import post_named
    from modules.tools.discovery.social_tool_common import closed
    from services.socials_post_delete import refusal

    off = closed(db, workspace_id)
    if off is not None:
        return None, off["error"]
    post, problem = post_named(db, workspace_id, ref)
    if problem:
        return None, problem
    said = refusal(db, post)
    return (None, said) if said else (post, None)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call of ``action`` before anybody is asked: None when it may be asked about, or the
    refusal that is the call's answer. Fails closed: an error is logged and the call is refused."""
    if action != DELETE:
        return None
    try:
        _post, said = await run_in_threadpool(deletable, db, workspace_id, (params or {}).get(POST_ID))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-socials] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)
    return _failed(said) if said else None


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any],
                 action: Optional[str]) -> Tuple[List[Any], List[Any]]:
    """(found, missing) for a delete's card: the post by its title, its status and what the delete does; or the
    post it cannot name, with why. Empty for every other action, and when the lookup fails (the card is staged as
    ``subject_targets`` stages one it cannot name; the handler checks the post again on the run)."""
    from modules.tools.execution.subject_targets import Target

    if action != DELETE or not isinstance(params, Mapping):
        return [], []
    raw = params.get(POST_ID)
    try:
        post, said = deletable(db, workspace_id, raw)
    except Exception:  # noqa: BLE001 — logged; a lookup that fails is not a verdict, so the card names nothing
        logger.exception("[prd299-socials] could not name the post on a delete's card")
        return [], []
    if post is None:
        return [], [Target(POST_ID, raw, POST_NOUN, why=said)]
    title = str(post.title or "")[:TITLE_CHARS] or None
    return [Target(POST_ID, str(post.id), POST_NOUN, title, CARD_LABEL.format(status=post.status))], []


__all__ = ["CARD_LABEL", "COULD_NOT_CHECK", "DELETE", "NO_DELIVERABLES", "card_targets", "deletable", "key_rule",
           "photo_refused_to_a_key"]
