"""PRD-300 §5.1 and §5.3 step 1: the envelope of a page document, refused with ``PageRefused('shape')``.

A page, stored, is one A2UI 1.0 ``createSurface`` message that holds layout and feed definitions, never data. In
this order:

1. it nests at most ``DOCUMENT_MAX_DEPTH`` objects and lists deep (read without recursion, so a document nested
   hundreds deep is a refusal, never a fault of the code that copies it), and its canonical JSON is at most
   ``DOCUMENT_MAX_BYTES`` (a module's page read as it was stored passes its own cap, ``check_envelope``);
2. it is an object with exactly ``version`` (``"1.0"``) and ``createSurface``;
3. ``createSurface`` is an object with only ``surfaceId``, ``catalogId``, ``components`` and ``metadata``: a
   ``dataModel``, a ``theme`` or a ``sendDataModel`` is refused with the reason, as is any other key;
4. ``catalogId`` is core's catalogue;
5. ``metadata`` holds only ``extensions``, and the extensions hold only the page's own by its kind: a dashboard's
   feeds (``FEEDS_EXTENSION``, an object) or a module page's lock (``PAGE_EXTENSION``, ``{"locked": bool}``).

The feeds' keys and count, and what the components name, are the kind rule's (``by_kind.py``).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from services.a2ui_pages.catalogue import (
    A2UI_VERSION, CATALOG_ID, DASHBOARD, DOCUMENT_MAX_BYTES, FEEDS_EXTENSION, LOCKED_KEY, PAGE_EXTENSION,
)
from services.a2ui_pages.errors import SHAPE, PageRefused
from services.marketplace_bundles.canonical import canonical_bytes
from services.marketplace_bundles.errors import BundleError
from services.module_host.errors import shown

VERSION_KEY, CREATE_KEY = "version", "createSurface"
SURFACE_KEY, CATALOG_KEY, COMPONENTS_KEY, METADATA_KEY = "surfaceId", "catalogId", "components", "metadata"
EXTENSIONS_KEY = "extensions"
MESSAGE_KEYS = (VERSION_KEY, CREATE_KEY)
CREATE_KEYS = (SURFACE_KEY, CATALOG_KEY, COMPONENTS_KEY, METADATA_KEY)
EXTENSION_OF = {DASHBOARD: FEEDS_EXTENSION}

# Deeper than any page needs: the deepest place a page has is a tool feed's parameter, itself at most 16 deep.
DOCUMENT_MAX_DEPTH = 40

NOT_JSON = "{where}: the document holds a value JSON cannot carry."
TOO_DEEP = ("{where}: the document nests objects and lists more than " + str(DOCUMENT_MAX_DEPTH) + " deep: a page "
            "is never nested that far.")
TOO_LARGE = "{where}: the document is over {most} bytes as JSON: a page is at most 64 KiB."
NOT_A_MESSAGE = ("{where}: a page is one A2UI message, a JSON object with \"version\" and \"createSurface\".")
MESSAGE_KEY = ("{where}: the document has the key {key}, which a page does not have: a page is one message with "
               "\"version\" and \"createSurface\" only.")
MESSAGE_MISSING = "{where}: the document has no {key}: a page is one message with \"version\" and \"createSurface\"."
WRONG_VERSION = ("{where}: the version is {value}, and a page is an A2UI message of version \"" + A2UI_VERSION
                 + "\".")
NOT_AN_OBJECT = "{where}: {subject} is not a JSON object."
# Why the keys a2ui allows in createSurface but a stored page does not have are refused.
STORED_LAYOUT_ONLY = {
    "dataModel": ("{where}: createSurface has a dataModel: a stored page holds layout and feed definitions, never "
                  "data. Its data is added each time the page is read."),
    "theme": "{where}: createSurface has a theme: A2UI 1.0 has none, and the host styles every page.",
    "sendDataModel": ("{where}: createSurface has sendDataModel: a page never sends its data back, so it does not "
                      "ask to."),
}
CREATE_KEY_NOT_TAKEN = ("{where}: createSurface has the key {key}, which a page does not have: it has surfaceId, "
                        "catalogId, components and, optionally, metadata.")
NO_CATALOG = "{where}: createSurface names no catalogId: a page names core's catalogue, " + CATALOG_ID + "."
FOREIGN_CATALOG = ("{where}: the catalogId is {value}, which is not core's catalogue: a page uses only "
                   + CATALOG_ID + ".")
METADATA_KEY_NOT_TAKEN = "{where}: metadata has the key {key}: a page's metadata holds only extensions."
EXTENSION_NOT_TAKEN = ("{where}: the extensions hold {key}, which {kind} does not take: it takes only {allowed}.")
LOCK_FORM = ("{where}: the extension " + PAGE_EXTENSION + " is {{\"" + LOCKED_KEY + "\": true}} or "
             "{{\"" + LOCKED_KEY + "\": false}} and holds nothing else.")
KIND_WORDS = {DASHBOARD: "a dashboard"}
MODULE_WORDS = "a module's page"


def check_envelope(value: Any, *, kind: str, where: str, max_bytes: Optional[int] = DOCUMENT_MAX_BYTES) -> None:
    """``value`` is one ``createSurface`` message a stored page may be (module docstring); ``PageRefused('shape')``
    naming ``where`` otherwise. ``max_bytes`` is the most its canonical JSON may be: ``DOCUMENT_MAX_BYTES`` for a
    page written now; None for a module's page read as it was taken when it was stored (PRD-300 §5.12), whose size
    was bounded by what took it then."""
    _check_depth(value, where)
    _check_size(value, where, max_bytes)
    if not isinstance(value, dict):
        raise PageRefused(SHAPE, NOT_A_MESSAGE.format(where=where))
    extra = next((key for key in value if key not in MESSAGE_KEYS), None)
    if extra is not None:
        raise PageRefused(SHAPE, MESSAGE_KEY.format(where=where, key=shown(extra)))
    missing = next((key for key in MESSAGE_KEYS if key not in value), None)
    if missing is not None:
        raise PageRefused(SHAPE, MESSAGE_MISSING.format(where=where, key=missing))
    if value[VERSION_KEY] != A2UI_VERSION:
        raise PageRefused(SHAPE, WRONG_VERSION.format(where=where, value=shown(value[VERSION_KEY])))
    _check_create(value[CREATE_KEY], where)
    _check_metadata(value[CREATE_KEY], kind, where)


def _check_depth(value: Any, where: str) -> None:
    """The document nests objects and lists at most ``DOCUMENT_MAX_DEPTH`` deep, read with a list, not by
    recursion."""
    pending = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        children = item.values() if isinstance(item, Mapping) else item if isinstance(item, (list, tuple)) else ()
        if children and depth > DOCUMENT_MAX_DEPTH:
            raise PageRefused(SHAPE, TOO_DEEP.format(where=where))
        pending.extend((child, depth + 1) for child in children)


def _check_size(value: Any, where: str, most: Optional[int]) -> None:
    """The document is JSON, and its canonical JSON (sorted keys, compact, UTF-8) is at most ``most`` bytes (any
    size when ``most`` is None)."""
    try:
        size = len(canonical_bytes(value))
    except BundleError:
        raise PageRefused(SHAPE, NOT_JSON.format(where=where)) from None
    if most is not None and size > most:
        raise PageRefused(SHAPE, TOO_LARGE.format(where=where, most=most))


def _check_create(create: Any, where: str) -> None:
    """``createSurface`` has only a stored page's keys and names core's catalogue."""
    if not isinstance(create, dict):
        raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where, subject="createSurface"))
    extra = next((key for key in create if key not in CREATE_KEYS), None)
    if extra in STORED_LAYOUT_ONLY:
        raise PageRefused(SHAPE, STORED_LAYOUT_ONLY[extra].format(where=where))
    if extra is not None:
        raise PageRefused(SHAPE, CREATE_KEY_NOT_TAKEN.format(where=where, key=shown(extra)))
    if CATALOG_KEY not in create:
        raise PageRefused(SHAPE, NO_CATALOG.format(where=where))
    if create[CATALOG_KEY] != CATALOG_ID:
        raise PageRefused(SHAPE, FOREIGN_CATALOG.format(where=where, value=shown(create[CATALOG_KEY])))


def _check_metadata(create: Mapping[str, Any], kind: str, where: str) -> None:
    """``metadata``, when given, holds only ``extensions``, which hold only the page's own by its kind."""
    if METADATA_KEY not in create:
        return
    metadata = create[METADATA_KEY]
    if not isinstance(metadata, dict):
        raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where, subject="metadata"))
    extra = next((key for key in metadata if key != EXTENSIONS_KEY), None)
    if extra is not None:
        raise PageRefused(SHAPE, METADATA_KEY_NOT_TAKEN.format(where=where, key=shown(extra)))
    extensions = metadata.get(EXTENSIONS_KEY, {})
    if not isinstance(extensions, dict):
        raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where, subject="metadata.extensions"))
    allowed = EXTENSION_OF.get(kind, PAGE_EXTENSION)
    extra = next((key for key in extensions if key != allowed), None)
    if extra is not None:
        raise PageRefused(SHAPE, EXTENSION_NOT_TAKEN.format(
            where=where, key=shown(extra), kind=KIND_WORDS.get(kind, MODULE_WORDS), allowed=allowed))
    if allowed in extensions:
        _check_extension(allowed, extensions[allowed], where)


def _check_extension(name: str, value: Any, where: str) -> None:
    """The feeds are an object (what each holds is the feeds' own check); the lock is ``{"locked": bool}``."""
    if name == FEEDS_EXTENSION:
        if not isinstance(value, dict):
            raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where, subject=f"the extension {FEEDS_EXTENSION}"))
        return
    if not isinstance(value, dict) or set(value) != {LOCKED_KEY} or not isinstance(value[LOCKED_KEY], bool):
        raise PageRefused(SHAPE, LOCK_FORM.format(where=where))


def extension(create: Mapping[str, Any], name: str) -> Optional[Any]:
    """The extension ``name`` of a ``createSurface`` whose envelope passed, or None when it has none."""
    metadata = create.get(METADATA_KEY) or {}
    return (metadata.get(EXTENSIONS_KEY) or {}).get(name)


__all__ = ["CREATE_KEY", "COMPONENTS_KEY", "SURFACE_KEY", "VERSION_KEY", "check_envelope", "extension"]
