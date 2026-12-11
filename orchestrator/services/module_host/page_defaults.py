"""PRD-288 §11.5 and §11.6 (D40, D41), on A2UI (PRD-300 §5.12, US-220) — the default document of each described page
a module ships.

A described page is a page of a data ``screens`` part; it names its ``document``, one of the part's files
(``manifest_pages.py``). ``default_pages(manifest, files, declared)`` reads each such file as JSON and checks it as
every module's page is checked (``page_format.checked_module_page``: an A2UI 1.0 ``createSurface`` on core's
catalogue, then the meaning check against the module's declared types and actions, ``declared``, §11.1, and the ids
of ALL its pages, built-in and described, which ``open``, ``create``, ``then`` and an ``open_page`` event may name).
A file in the old format, ``automatos-page/v1``, is converted with the one converter first (``page_format.as_a2ui``)
and then checked the same way. A file in A2UI whose package arrives now is at most 64 KiB; a stored package's file
and a file in the old format are read with no cap of their own (``page_format.AS_STORED``: the package's size bounds
them), so a page a workspace already has never stops showing. Each page's default is kept as the checked A2UI message (its surface id
``module_surface_id``), with the sha256 of the canonical JSON of the FILE as the package ships it, in whatever format
it ships it (``digest_of``, which a workspace's version remembers, §11.6: a version saved before the move is not out of
date because of it) and whether the page is locked (``page_meaning.locked_by``). Every problem is
``ManifestRefused('page', sentence)`` naming the file: a file the package lacks, a file that is not JSON or not a
JSON object, and each refusal of the page check, in its own words. Run when a package's files arrive
(``content.check_content``, with ``arriving``), so a package whose pages do not read is never stored; then a page in
the old format is refused after ``MODULE_PAGES_V1_UNTIL`` (``page_format.check_v1_still_taken``). A stored package is
read without that date: a page it ships in the old format is converted whenever it is read.

``default_pages_for(package)`` gives the same from a stored package: ``{}`` until every file is stored. Its file
texts are a deferred column, so each module's defaults are worked out once per stored manifest and kept in a small
bounded map, as ``manifest_cache`` keeps parsed manifests: served while the stored manifest equals the one they were
read from (its files are pinned by the sha256 the manifest lists, so an equal manifest has equal files). Each caller
gets its own copy of every document. ``clear_cache`` forgets them (tests).
"""
from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from core.models.module_host import ModulePackage
from services.a2ui_pages.catalogue import DOCUMENT_MAX_BYTES
from services.a2ui_pages.document import PageRefused, digest_of
from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest, Page
from services.module_host.manifest_cache import parsed_manifest
from services.module_host.page_format import (
    AS_STORED, PAGE_CODE, as_a2ui, check_v1_still_taken, checked_module_page, is_page_v1, module_surface_id,
)
from services.module_host.page_meaning import locked_by
from services.module_host.records.declared import Declared, declared_of

# How many modules' defaults one process keeps; the least recently used goes first.
DEFAULTS_CACHE_SIZE = 512

WHERE_FILE = "The page document {path}"
FILE_NOT_GIVEN = "The page document {path} is not among the package's files: send every file the manifest lists."
NOT_JSON = "The page document {path} is not JSON: a page document is one JSON object."
NOT_AN_OBJECT = "The page document {path} is JSON but not an object: a page document is one JSON object."


@dataclass(frozen=True)
class DefaultPage:
    """A described page and the document the module ships for it: ``document``, checked, as A2UI; ``digest``, the
    digest of the file as shipped; and whether it is locked."""

    page: Page
    document: Mapping[str, Any]
    digest: str
    locked: bool


def documented_pages(manifest: Manifest) -> Tuple[Page, ...]:
    """The manifest's described pages, in its order: those that name a document."""
    return tuple(page for page in manifest.pages if page.document is not None)


def default_pages(manifest: Manifest, files: Mapping[str, str], declared: Declared, *,
                  arriving: bool = False) -> Dict[str, DefaultPage]:
    """Every described page of ``manifest``, by page id, its document read from ``files`` and checked against
    ``declared`` and the ids of all the manifest's pages. ``{}`` for a module with none. ``arriving`` when the
    package's files arrive now (install or update): a page in the old format is then refused after
    ``MODULE_PAGES_V1_UNTIL``. Raises ``ManifestRefused('page', sentence)`` naming the file."""
    page_ids = frozenset(page.id for page in manifest.pages)
    return {page.id: _default_page(manifest.id, page, files, declared, page_ids, arriving)
            for page in documented_pages(manifest)}


def _default_page(module_id: str, page: Page, files: Mapping[str, str], declared: Declared,
                  page_ids: FrozenSet[str], arriving: bool) -> DefaultPage:
    """One described page's default, read, converted from the old format when it is in it, and checked."""
    path = shown(page.document)
    value = _read(files, page.document, path)
    if arriving:
        check_v1_still_taken(value, path)
    surface_id = module_surface_id(module_id, page.id)
    max_bytes = DOCUMENT_MAX_BYTES if arriving and not is_page_v1(value) else AS_STORED
    try:
        checked = checked_module_page(as_a2ui(value, surface_id), declared, page_ids, surface_id=surface_id,
                                      where=WHERE_FILE.format(path=path), max_bytes=max_bytes)
    except PageRefused as refused:
        raise ManifestRefused(PAGE_CODE, refused.message) from refused
    return DefaultPage(page=page, document=checked.document, digest=digest_of(value),
                       locked=locked_by(checked.document, declared))


def _read(files: Mapping[str, str], name: str, path: str) -> Dict[str, Any]:
    """The file ``name`` of ``files`` read as one JSON object (``path`` is how a refusal shows its name)."""
    text = files.get(name)
    if not isinstance(text, str):
        raise ManifestRefused(PAGE_CODE, FILE_NOT_GIVEN.format(path=path))
    try:
        value = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise ManifestRefused(PAGE_CODE, NOT_JSON.format(path=path)) from error
    if not isinstance(value, dict):
        raise ManifestRefused(PAGE_CODE, NOT_AN_OBJECT.format(path=path))
    return value


# --------------------------------------------------------------------------- from a stored package


@dataclass(frozen=True)
class _Kept:
    """A stored manifest, copied when its defaults were read, and those defaults."""

    manifest: Any
    pages: Mapping[str, DefaultPage]


class _DefaultsCache:
    """A bounded map of module id to the defaults of its last stored manifest, safe across threadpool workers."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: "OrderedDict[str, _Kept]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, module_id: str, manifest: Mapping[str, Any]) -> Optional[Mapping[str, DefaultPage]]:
        """The defaults read for ``module_id`` from ``manifest``, or None when they were not, or not from this one."""
        with self._lock:
            kept = self._items.get(module_id)
            if kept is None or kept.manifest != manifest:
                return None
            self._items.move_to_end(module_id)
            return kept.pages

    def put(self, module_id: str, kept: _Kept) -> None:
        """Keep ``kept`` as the module's defaults; the least recently used goes when the map is full."""
        with self._lock:
            self._items[module_id] = kept
            self._items.move_to_end(module_id)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        """Forget every module's defaults."""
        with self._lock:
            self._items.clear()


_cache = _DefaultsCache(DEFAULTS_CACHE_SIZE)


def default_pages_for(package: ModulePackage) -> Dict[str, DefaultPage]:
    """The described pages' defaults of a stored package (``default_pages``), read once per stored manifest; ``{}``
    while not every file is stored. Each call gets its own copy of every document. Raises ``ManifestRefused`` when
    the stored package no longer reads (nothing is kept then)."""
    if not package.all_files_stored:
        return {}
    stored = package.manifest or {}
    pages = _cache.get(package.module_id, stored)
    if pages is None:
        pages = _read_stored(package, stored)
        _cache.put(package.module_id, _Kept(manifest=copy.deepcopy(dict(stored)), pages=pages))
    return {page_id: replace(entry, document=copy.deepcopy(entry.document)) for page_id, entry in pages.items()}


def _read_stored(package: ModulePackage, stored: Mapping[str, Any]) -> Mapping[str, DefaultPage]:
    """The package's defaults, read from its stored files; the files are loaded only when it has a described page."""
    manifest = parsed_manifest(package.module_id, stored)
    if not documented_pages(manifest):
        return MappingProxyType({})
    files = dict(package.files or {})
    return MappingProxyType(default_pages(manifest, files, declared_of(manifest, files)))


def clear_cache() -> None:
    """Forget every module's defaults (tests; a process restart does the same)."""
    _cache.clear()


__all__ = [
    "DEFAULTS_CACHE_SIZE", "DefaultPage", "PAGE_CODE", "clear_cache", "default_pages", "default_pages_for",
    "documented_pages",
]
