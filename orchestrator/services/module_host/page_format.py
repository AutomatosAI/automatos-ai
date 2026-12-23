"""PRD-300 §5.12 (US-220, D19): a module's page is an A2UI 1.0 message, and the old format is read until a date.

A module's page is checked, stored and served as one A2UI 1.0 ``createSurface`` message on core's catalogue
(``services.a2ui_pages``). This file holds what every reader and writer of a module's page shares:

* ``module_surface_id(module_id, page_id)``: the page's surface id, the one function the migration, the reads and
  the routes use. ``"module_"``, the module's namespace, ``"_"``, its slug, ``"__"`` and the page's id, each hyphen
  an underscore: the form of a dashboard's surface id (``a2ui_pages.document.dashboard_surface_id``: a kind, then
  the owner, in the lower-case, digits and underscores of a component's id). No two pages share one: a namespace
  holds no hyphen or underscore, a slug never two hyphens in a row and never one at its end, so the first ``"__"``
  after the namespace ends the slug, and a page's id starts with a letter;
* ``checked_module_page(value, declared, page_ids, surface_id=..., where=..., max_bytes=...)``: the one check of a
  module's page, ``checked_page(kind=MODULE_PAGE)`` and then the meaning check against the module (``page_meaning``).
  A page written now is at most 64 KiB; a page read as it was stored (a workspace's version, a stored package's
  page) or shipped in the old format passes ``AS_STORED``, no cap of its own: the old format had none (a package's
  size and a request's body bounded it), and a page a workspace already has never stops showing;
* ``is_page_v1`` and ``as_a2ui``: a document in ``automatos-page/v1`` (it says ``"format": "automatos-page/v1"``)
  read as A2UI with the one converter (``a2ui_pages.convert.from_page_v1``). A stored version the migration left in
  the old format, and a package's page that ships in it, are read this way; a write in it is refused
  (``OLD_FORMAT_WRITE``);
* ``check_v1_still_taken``: a package whose files arrive with a page in the old format is taken until the end of
  ``config.MODULE_PAGES_V1_UNTIL`` (UTC) and refused after it, with a sentence that names the file, the format, the
  date and what to do. A package stored before the date is still read, after it too.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, FrozenSet, Mapping, Optional

from config import config
from services.a2ui_pages.catalogue import DOCUMENT_MAX_BYTES, MODULE_PAGE
from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import CheckedPage, checked_page, components_of
from services.a2ui_pages.envelope import CREATE_KEY, SURFACE_KEY
from services.module_host.errors import ManifestRefused
from services.module_host.ids import ID_SEPARATOR
from services.module_host.page_meaning import check_meaning
from services.module_host.records.declared import Declared

PAGE_V1 = "automatos-page/v1"
V1_FORMAT_KEY = "format"
SURFACE_PREFIX = "module_"
HYPHEN, UNDERSCORE = "-", "_"
PAGE_SEPARATOR = "__"
PAGE_CODE = "page"
# The size cap of a page read as it was stored, or shipped in the old format (module docstring): none of its own.
AS_STORED: Optional[int] = None

OLD_FORMAT_WRITE = ("The document is in the page format " + PAGE_V1 + ", which is no longer saved: the page format is "
                    "A2UI now, one A2UI 1.0 createSurface message on core's catalogue. Read the page again and change "
                    "the document it answers.")
V1_NO_LONGER_TAKEN = ("The page document {path} is in the page format " + PAGE_V1 + ", which this install took only "
                      "until {until}. Release the module with its pages in A2UI: each page one A2UI 1.0 createSurface "
                      "message on core's catalogue.")


def module_surface_id(module_id: str, page_id: str) -> str:
    """The surface id of the page ``page_id`` of the module ``module_id`` (module docstring):
    ``module_<namespace>_<slug>__<page id>``, each hyphen an underscore."""
    namespace, _, slug = module_id.partition(ID_SEPARATOR)
    return (SURFACE_PREFIX + namespace + UNDERSCORE + slug.replace(HYPHEN, UNDERSCORE) + PAGE_SEPARATOR
            + page_id.replace(HYPHEN, UNDERSCORE))


def checked_module_page(value: Any, declared: Declared, page_ids: FrozenSet[str], *, surface_id: str,
                        where: str, max_bytes: Optional[int] = DOCUMENT_MAX_BYTES) -> CheckedPage:
    """``value`` as a module's page that passes PRD-300 §5.3 (``checked_page(kind=MODULE_PAGE)``, its size cap
    ``max_bytes``: ``AS_STORED`` for a page read as it was stored) and the meaning check against the module's
    ``declared`` types and actions and its ``page_ids``: the checked page, its ``surfaceId`` the one given. Raises
    ``PageRefused`` with a sentence naming ``where``. Never changes ``value``."""
    page = checked_page(value, kind=MODULE_PAGE, surface_id=surface_id, where=where, max_bytes=max_bytes)
    check_meaning(components_of(page.document), declared, frozenset(page_ids), where)
    return page


def is_page_v1(value: Any) -> bool:
    """Whether ``value`` is a page in the old format: an object that says ``"format": "automatos-page/v1"``."""
    return isinstance(value, Mapping) and value.get(V1_FORMAT_KEY) == PAGE_V1


def as_a2ui(value: Any, surface_id: str) -> Any:
    """``value`` as an A2UI page: converted when it is in the old format, else a copy whose ``surfaceId`` (when it
    is a ``createSurface`` message) is the one given. Anything else comes back as it is, for the check to name what
    is wrong. Never changes ``value``."""
    if is_page_v1(value):
        return from_page_v1(value, surface_id=surface_id)
    create = value.get(CREATE_KEY) if isinstance(value, Mapping) else None
    if not isinstance(create, Mapping):
        return value
    return {**value, CREATE_KEY: {SURFACE_KEY: surface_id, **{key: item for key, item in create.items()
                                                              if key != SURFACE_KEY}}}


def v1_taken_until() -> date:
    """The last day (UTC) a package whose files arrive may ship a page in the old format."""
    return config.MODULE_PAGES_V1_UNTIL


def check_v1_still_taken(value: Any, path: str, today: Optional[date] = None) -> None:
    """``ManifestRefused('page')`` naming the file ``path`` when ``value`` is a page in the old format and the day
    (``today``, UTC by default) is after ``v1_taken_until()``; nothing otherwise."""
    if not is_page_v1(value):
        return
    until = v1_taken_until()
    if (today or datetime.now(timezone.utc).date()) > until:
        raise ManifestRefused(PAGE_CODE, V1_NO_LONGER_TAKEN.format(path=path, until=until.isoformat()))


def served(document: Mapping[str, Any], surface_id: str) -> Dict[str, Any]:
    """A stored or shipped page as a route answers it: A2UI (converted from the old format when it is in it), with
    the surface id given, as new plain data."""
    return _plain(as_a2ui(document, surface_id))


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data: every mapping a new dict and every sequence a new list."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "AS_STORED", "OLD_FORMAT_WRITE", "PAGE_V1", "V1_NO_LONGER_TAKEN", "as_a2ui", "check_v1_still_taken", "checked_module_page",
    "is_page_v1", "module_surface_id", "served", "v1_taken_until",
]
