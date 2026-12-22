"""A template's photo spot filled with a picture (PRD-251B, 3 Oct 2026 pass).

A post whose template shows a photo keeps its template when a picture fills that spot, so its words sit
over the picture (``modules/socials/slot_photos.py``). Two routes fill one, and one action:

* ``POST /api/socials/posts/{post_id}/media`` with ``slot``: an uploaded picture (``api/socials_media_upload.py``),
  which reads the spot (``photo_spot``) and writes the record (``into_slot``) here;
* ``PUT /api/socials/posts/{post_id}/photos/{slot}`` and ``platform_set_social_post_photo``: a Library picture,
  one of the workspace's image Deliverables, copied under the post's prefix (``put_library_photo``).

The slot's record is a render setting: an approval stands, as a picked AI option's does. A post that is
rendering, publishing, published or archived cannot change. Each refusal is a ``SocialsError``: the routes map
it to their status codes (``NotInLibrary`` 404, ``StorageUnavailable`` 503, ``InvalidPost`` 422,
``IllegalTransition`` 409, ``PostNotFound`` 404), and the action answers its sentence.

``media_store.MediaStore`` and ``media_urls.deliverable_file`` are read through their modules when a call runs.
"""
from __future__ import annotations

from typing import Any, Dict

from core.models.core import DocumentTemplate
from core.models.socials import SocialPost
from modules.socials import media_store, media_urls, service, slot_photos
from modules.socials.recipes.footage import locked_post

STORAGE_UNAVAILABLE = "Object storage is not configured, so a file cannot be uploaded."
NOT_IN_LIBRARY = "That file is not in this workspace's Deliverables."
PICTURE_TYPE = "image/"
DEFAULT_PICTURE_TYPE = "image/png"


class NotInLibrary(service.SocialsError):
    """The Deliverable is not the workspace's (another workspace's or a deleted one included)."""

    def __init__(self) -> None:
        super().__init__(NOT_IN_LIBRARY)


class StorageUnavailable(service.SocialsError):
    """Object storage is not configured, so no file can be stored or copied."""

    def __init__(self) -> None:
        super().__init__(STORAGE_UNAVAILABLE)


def _posts_api() -> Any:
    """``api/socials.py``: the post's compare-and-set commit, read when a call runs."""
    from api import socials

    return socials


def editable(post: SocialPost) -> None:
    """Raise ``IllegalTransition`` unless ``post`` is in a status an edit may change."""
    if post.status not in service.EDITABLE_STATUSES:
        raise service.IllegalTransition(post.status, service.ACTION_EDIT)


def photo_spot(db: Any, post: SocialPost, slot: str) -> Dict[str, Any]:
    """The post's template's photo spot ``slot`` (the workspace's own template); ``InvalidPost`` otherwise."""
    row = None
    if post.template_id is not None:
        row = (
            db.query(DocumentTemplate.blocks)
            .filter(DocumentTemplate.id == post.template_id, DocumentTemplate.workspace_id == post.workspace_id)
            .first()
        )
    return dict(slot_photos.photo_spot(row.blocks if row is not None else None, slot))


def into_slot(db: Any, post: SocialPost, slot: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """The photo spot holds ``record`` now: the post read locked (footage is written whole, and a slot's AI
    options may be settling in the background), then the compare-and-set commit; the saved post."""
    locked = locked_post(db, post.workspace_id, post.id)
    if locked is None:
        raise service.PostNotFound()
    editable(locked)
    status, content_hash = locked.status, locked.content_hash
    slot_photos.with_own_file(locked, slot, record)
    return _posts_api()._commit_unchanged(db, locked, status=status, content_hash=content_hash)


def library_picture(db: Any, post: SocialPost, deliverable_id: str) -> media_urls.MediaFile:
    """The workspace's Deliverable as a stored picture: ``NotInLibrary`` when it is not the workspace's,
    ``InvalidPost`` when it is not a picture in object storage."""
    found = media_urls.deliverable_file(db, post.workspace_id, deliverable_id)
    if found is None:
        raise NotInLibrary()
    if found.key is None:
        raise service.InvalidPost(found.error or media_urls.NOT_IN_STORAGE)
    if not (found.content_type or "").startswith(PICTURE_TYPE):
        raise service.InvalidPost(slot_photos.NOT_A_PICTURE)
    return found


def put_library_photo(db: Any, post: SocialPost, slot: str, deliverable_id: str) -> Dict[str, Any]:
    """A Library picture fills the post's template's photo spot ``slot``: checked in the routes' order (the
    post's status, the spot, the picture, storage), copied under the post's prefix and recorded as the slot's
    file, committed; the saved post (``SocialPost.to_dict``)."""
    editable(post)
    spec = photo_spot(db, post, slot)
    picture = library_picture(db, post, deliverable_id)
    store = media_store.MediaStore()
    if not store.configured():
        raise StorageUnavailable()
    name = slot_photos.library_name(picture.deliverable_id, picture.name)
    store.copy(picture.key, media_store.media_key(post.workspace_id, post.id, name))
    record = slot_photos.own_file_record(
        spec, slot, source=service.OWN_FILE_LIBRARY, deliverable_id=picture.deliverable_id, name=name,
        content_type=picture.content_type or DEFAULT_PICTURE_TYPE, size=picture.bytes,
    )
    return into_slot(db, post, slot, record)


__all__ = ["NOT_IN_LIBRARY", "STORAGE_UNAVAILABLE", "NotInLibrary", "StorageUnavailable", "editable", "into_slot",
           "library_picture", "photo_spot", "put_library_photo"]
