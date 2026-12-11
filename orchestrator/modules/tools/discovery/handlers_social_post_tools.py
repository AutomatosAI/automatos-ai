"""PRD-299 Wave 4 (socials): five more Socials tools, over what the /api/socials routes run.

* ``list_social_music``: the music library a video may use instead of its template's track
  (``GET /api/socials/music``, ``modules/socials/music.music_library``). The renderer's error is never handed on:
  a library that cannot be read answers ``MUSIC_UNAVAILABLE``.
* ``list_social_voice_examples``: the workspace's voice examples, newest first: the copy an agent drafted and the
  copy approved instead (``GET /api/socials/voice-examples``, ``voice_examples.examples``).
* ``search_social_sources``: what a post's fact or figure can cite (``GET /api/socials/sources``,
  ``sources.search``), read on a server key's turn as ``social_source_key_view`` says.
* ``set_social_post_photo``: a Library picture fills a photo spot of the post's template
  (``PUT /api/socials/posts/{post_id}/photos/{slot}``, ``services/socials_library_photo.put_library_photo``);
  a server key's turn as ``social_post_tool_key_rules`` says.
* ``delete_social_post``: the post is deleted (``DELETE /api/socials/posts/{post_id}``,
  ``services/socials_post_delete``). The registry asks a person first. A call a person drives is held to the
  route's permission (``documents:delete``: owners and admins).

With Socials off for the workspace every tool refuses and reads or writes nothing.
"""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.social_tool_common import closed, refused

SLOT_MAX_CHARS = 64  # api/socials_media_upload.py: a photo spot's name
DELIVERABLE_ID_MAX_CHARS = 64  # api/socials_media_upload.PhotoRequest
DELETE_PERMISSION = "documents:delete"  # api/socials_delete.CAN_DELETE
NOT_A_KIND = "kind must be one of {kinds}."
NOT_A_QUERY = "q must be text of at most {most} characters."
NOT_A_LIMIT = "limit must be a whole number from 1 to {most}."
NOT_A_SLOT = "slot must be the name of a photo spot of the post's template, at most {most} characters."
NOT_A_DELIVERABLE = "deliverable_id must be a Deliverable's id (platform_list_deliverables lists them)."
NOT_YOURS_TO_DELETE = ("Deleting a Socials post is for the workspace's owners and admins (documents:delete), and the "
                       "person this call is made for is neither. Nothing was deleted.")
PHOTO_SET = "The photo spot {slot} holds the picture now; the template and its words stay."
DELETED = "Deleted the post: its channel rows and any scheduled publish went with it."


class _Refused(Exception):
    """A call refused before anything is read or saved; its message is the answer."""


async def list_social_music(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The music library: each track's id, title, artist, style, length and credit, and whether it is available."""
    from modules.socials.music import MUSIC_UNAVAILABLE, MusicUnavailable, music_library

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    try:
        library = await music_library(workspace_id)
    except MusicUnavailable:
        return refused(MUSIC_UNAVAILABLE)
    return {"success": True, **library, "total": len(library["tracks"])}


async def list_social_voice_examples(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's voice examples, newest first: ``id``, ``post_id``, ``draft``, ``approved``, ``created_at``."""
    from modules.socials import voice_examples

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    rows = [row.to_dict() for row in voice_examples.examples(db, workspace_id)]
    return {"success": True, "examples": rows, "total": len(rows)}


def _kinds(value: Any) -> tuple:
    from modules.socials.service import SOURCE_KINDS

    if value in (None, ""):
        return SOURCE_KINDS
    if value not in SOURCE_KINDS:
        raise _Refused(NOT_A_KIND.format(kinds=", ".join(SOURCE_KINDS)))
    return (value,)


def _query(value: Any) -> Optional[str]:
    from modules.socials.sources import SEARCH_QUERY_MAX_CHARS

    if value is None:
        return None
    if not isinstance(value, str) or len(value) > SEARCH_QUERY_MAX_CHARS:
        raise _Refused(NOT_A_QUERY.format(most=SEARCH_QUERY_MAX_CHARS))
    return value


def _search_limit(value: Any) -> int:
    from modules.socials.sources import SEARCH_DEFAULT_LIMIT, SEARCH_MAX_LIMIT

    if value is None:
        return SEARCH_DEFAULT_LIMIT
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= SEARCH_MAX_LIMIT:
        raise _Refused(NOT_A_LIMIT.format(most=SEARCH_MAX_LIMIT))
    return value


async def search_social_sources(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Candidates a post's claim can be bound to, newest first, at most ``limit`` per kind: each one's ``kind``,
    ``ref`` and ``as_of`` are the source to store."""
    from modules.socials import sources
    from modules.tools.discovery.social_source_key_view import candidate_for_this_turn, kinds_for_this_turn

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    try:
        kinds, q, limit = _kinds(params.get("kind")), _query(params.get("q")), _search_limit(params.get("limit"))
    except _Refused as exc:
        return refused(str(exc))
    searched, not_read = kinds_for_this_turn(kinds)
    found = [candidate_for_this_turn(candidate) for kind in searched
             for candidate in sources.search(db, workspace_id, kind=kind, q=q, limit=limit)]
    answer = {"success": True, "candidates": found, "total": len(found)}
    return {**answer, "not_read": not_read} if not_read else answer


def _text(value: Any, most: int, said: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > most:
        raise _Refused(said)
    return value


def _photo_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Any:
    """The post the call names, checked for a server key (``social_post_tool_key_rules``)."""
    from modules.tools.discovery.social_post_ref import post_named
    from modules.tools.discovery.social_post_tool_key_rules import photo_refused_to_a_key

    post, problem = post_named(db, workspace_id, params.get("post_id"))
    if problem:
        raise _Refused(problem)
    said = photo_refused_to_a_key(post)
    if said:
        raise _Refused(said)
    return post


async def set_social_post_photo(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A Library picture (an image Deliverable of the workspace) fills a photo spot of the post's template."""
    from modules.socials import service
    from modules.tools.discovery.social_post_results import post_view
    from services.socials_library_photo import put_library_photo

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    try:
        slot = _text(params.get("slot"), SLOT_MAX_CHARS, NOT_A_SLOT.format(most=SLOT_MAX_CHARS))
        picture = _text(params.get("deliverable_id"), DELIVERABLE_ID_MAX_CHARS, NOT_A_DELIVERABLE)
        post = _photo_post(db, workspace_id, params)
        saved = put_library_photo(db, post, slot, picture)
    except _Refused as exc:
        return refused(str(exc))
    except service.SocialsError as exc:
        db.rollback()
        return refused(str(exc))
    return {"success": True, "post": post_view(saved, None), "slot": slot, "message": PHOTO_SET.format(slot=slot)}


def _a_person_may_not_delete(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> bool:
    """A call a person drives (``_driving_user_id``, server-set) is held to the route's permission; a call no
    person drives (an agent's run, a ticket's, a server key's after its card's yes) is not judged here."""
    from modules.policy.roles import workspace_has_permission
    from modules.tools.discovery.handlers_module_pages import role_of_user

    user_id, super_admin = params.get("_driving_user_id"), params.get("_driving_super_admin") is True
    if user_id is None and not super_admin:
        return False
    return not workspace_has_permission(role_of_user(db, workspace_id, user_id, super_admin), DELETE_PERMISSION)


async def delete_social_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete a post that has not gone out and is not rendering or publishing (the rule is checked again here, on
    the run after a person's yes); how many of its files left Deliverables."""
    from modules.tools.discovery.social_post_tool_key_rules import deletable
    from services.socials_post_delete import delete_post

    post, said = deletable(db, workspace_id, params.get("post_id"))
    if post is None:
        return refused(said)
    if _a_person_may_not_delete(db, workspace_id, params):
        return refused(NOT_YOURS_TO_DELETE)
    post_id, title = str(post.id), post.title
    retired = delete_post(db, workspace_id, post)
    return {"success": True, "deleted": post_id, "title": title, "files_retired": retired, "message": DELETED}


__all__ = ["DELETED", "NOT_YOURS_TO_DELETE", "delete_social_post", "list_social_music", "list_social_voice_examples",
           "search_social_sources", "set_social_post_photo"]
