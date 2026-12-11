"""PRD-300 §5.1 and §5.3 (US-102): a page document in A2UI 1.0, checked, and the small helpers its callers share.

``checked_page(value, kind=..., surface_id=..., where=...)`` is the one gate every page document passes, a
dashboard's version (``DASHBOARD``) or a module's page (``MODULE_PAGE``). It runs, in this order, and refuses the
first problem with ``PageRefused`` and a sentence naming ``where``, the component's id and what broke:

1. the envelope (``envelope.py``, code 'shape'): at most 64 KiB, one ``createSurface`` message of version 1.0 on
   core's catalogue, with no data, no theme, and only its kind's extension;
2. core's own rules from the catalogue's table (``shape.py``, code 'shape'; then ``tree.py``, code 'tree');
3. the A2UI library (``library.py``, code 'a2ui'): the message is valid A2UI 1.0 on core's catalogue;
4. by kind (``by_kind.py``, code 'name'): what a dashboard or a module's page may name.

Core's own rules come first, so the sentence a person or Auto reads is core's; the library is the proof that what
core accepts is A2UI 1.0. The result is new plain data with core's ``surfaceId``; ``value`` is never changed.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from services.a2ui_pages.by_kind import check_by_kind
from services.a2ui_pages.catalogue import (
    A2UI_VERSION, DASHBOARD, DOCUMENT_MAX_BYTES, FEEDS_EXTENSION, LOCKED_KEY, PAGE_EXTENSION, PAGE_KINDS,
)
from services.a2ui_pages.envelope import (
    COMPONENTS_KEY, CREATE_KEY, SURFACE_KEY, VERSION_KEY, check_envelope, extension,
)
from services.a2ui_pages.errors import PAGE_REFUSAL_CODES, PageRefused
from services.a2ui_pages.library import check_with_library
from services.a2ui_pages.shape import check_components
from services.a2ui_pages.tree import check_tree
from services.marketplace_bundles.canonical import revision_of

DATA_MODEL_KEY = "dataModel"
UPDATE_DATA_MODEL = "updateDataModel"
PATH_KEY, VALUE_KEY = "path", "value"
DASHBOARD_SURFACE_PREFIX = "dashboard_"
UNKNOWN_KIND = "kind must be one of {kinds}, not {kind!r}"


@dataclass(frozen=True)
class CheckedPage:
    """A page document that passed ``checked_page``.

    ``document``: the whole message, new plain data, ``{"version": "1.0", "createSurface": {...}}``, its surfaceId
    the one given. ``feeds``: the feed definitions by key exactly as written (``{}`` when the page has none); their
    insides are not checked here. ``locked``: a module page's ``PAGE_EXTENSION.locked`` when it says so, else
    None."""

    document: Dict[str, Any]
    feeds: Dict[str, Any]
    locked: Optional[bool]


def checked_page(value: Any, *, kind: str, surface_id: str, where: str = "the document",
                 max_bytes: Optional[int] = DOCUMENT_MAX_BYTES) -> CheckedPage:
    """``value`` as a page document of ``kind`` that passes PRD-300 §5.3 steps 1 to 3, and of step 4 what needs no
    database (module docstring), with ``surfaceId`` set to ``surface_id``. ``max_bytes`` is the envelope's size cap
    (``check_envelope``): 64 KiB unless the caller reads a module's page as it was stored. Never changes ``value``.
    Raises ``PageRefused``; a ``kind`` that is not one of ``PAGE_KINDS`` is a caller's mistake (``ValueError``)."""
    if kind not in PAGE_KINDS:
        raise ValueError(UNKNOWN_KIND.format(kinds=", ".join(PAGE_KINDS), kind=kind))
    check_envelope(value, kind=kind, where=where, max_bytes=max_bytes)
    create = value[CREATE_KEY]
    check_components(create.get(COMPONENTS_KEY), where)
    check_tree(create[COMPONENTS_KEY], where)
    document = _with_surface(value, surface_id)
    check_with_library(document, where)
    feeds = _plain(extension(create, FEEDS_EXTENSION) or {})
    check_by_kind(create[COMPONENTS_KEY], feeds, kind=kind, where=where)
    lock = extension(create, PAGE_EXTENSION) if kind != DASHBOARD else None
    return CheckedPage(document=document, feeds=feeds, locked=lock[LOCKED_KEY] if lock else None)


def _with_surface(value: Mapping[str, Any], surface_id: str) -> Dict[str, Any]:
    """``value`` as new plain data, its ``surfaceId`` (first in createSurface) the one given."""
    create = {key: item for key, item in value[CREATE_KEY].items() if key != SURFACE_KEY}
    return {VERSION_KEY: value[VERSION_KEY], CREATE_KEY: _plain({SURFACE_KEY: surface_id, **create})}


def digest_of(document: Mapping[str, Any]) -> str:
    """The sha256, in lower-case hex, of ``document``'s canonical JSON (the bundle format's ``revision_of``): the
    same for the same document whatever the order of its keys."""
    return revision_of(_plain(document))


def dashboard_surface_id(dashboard_id: Any) -> str:
    """A dashboard's surface id: ``"dashboard_"`` and the 32 hex characters of its id (a UUID, or its text)."""
    return DASHBOARD_SURFACE_PREFIX + uuid.UUID(str(dashboard_id)).hex


def _create(document: Mapping[str, Any]) -> Mapping[str, Any]:
    create = document.get(CREATE_KEY)
    return create if isinstance(create, Mapping) else {}


def components_of(document: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """A stored document's components, as new plain data (``[]`` when it has none)."""
    components = _create(document).get(COMPONENTS_KEY)
    return _plain(components) if isinstance(components, list) else []


def feeds_of(document: Mapping[str, Any]) -> Dict[str, Any]:
    """A stored document's raw feed definitions by key, as new plain data (``{}`` when it has none)."""
    feeds = extension(_create(document), FEEDS_EXTENSION)
    return _plain(feeds) if isinstance(feeds, Mapping) else {}


def locked_of(document: Mapping[str, Any]) -> Optional[bool]:
    """A stored module page's ``locked``, or None when it does not say."""
    lock = extension(_create(document), PAGE_EXTENSION)
    said = lock.get(LOCKED_KEY) if isinstance(lock, Mapping) else None
    return said if isinstance(said, bool) else None


def with_data_model(document: Mapping[str, Any], data_model: Mapping[str, Any]) -> Dict[str, Any]:
    """The stored message with ``createSurface.dataModel`` added: what a read serves. A new dict; neither argument
    is changed."""
    served = _plain(document)
    served[CREATE_KEY][DATA_MODEL_KEY] = _plain(data_model)
    return served


def data_model_update(surface_id: str, path: str, value: Any) -> Dict[str, Any]:
    """One A2UI 1.0 ``updateDataModel`` message: the data at ``path`` (a JSON Pointer) of the surface becomes
    ``value`` (``agent_to_renderer.json``: surfaceId and value required, path optional). A new dict."""
    return {VERSION_KEY: A2UI_VERSION,
            UPDATE_DATA_MODEL: {SURFACE_KEY: surface_id, PATH_KEY: path, VALUE_KEY: _plain(value)}}


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data: each mapping a new dict, each list or tuple a new list."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "CheckedPage", "PAGE_REFUSAL_CODES", "PageRefused", "checked_page", "components_of", "dashboard_surface_id",
    "data_model_update", "digest_of", "feeds_of", "locked_of", "with_data_model",
]
