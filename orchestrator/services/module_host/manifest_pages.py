"""PRD-288 §10.4 (D28) — the pages a built-in screens part lists, read for their meaning.

A built-in ``screens`` part lists its ``pages``, 1 to 50; no other part lists any. Each page is ``{id, path, label,
menu}``. The bundle format checks their shape (``marketplace_bundles.schema.MODULE_PAGE_SPEC``: the keys, the caps,
``menu`` true or false); this module checks their meaning and refuses the first problem with a sentence that names
the field and the name that broke the rule, as ``manifest.py`` does for the rest of a manifest:

* the id is a lower-case letter, then up to 31 lower-case letters, digits or hyphens, and is once in the manifest;
* the path is the page's place under the module's own page ``/m/<namespace>/<slug>``: empty for that page itself, or
  one to four segments of lower-case letters, digits and hyphens joined by ``/``, with no leading or trailing
  ``/``; and it is once in the manifest;
* the label shows something: at least one letter, digit, punctuation mark or symbol (Unicode categories L, N, P
  and S), so a label of spaces or of zero-width characters is refused; and it holds no control character
  (category Cc). A format character (category Cf, such as a zero-width joiner) is kept: some languages need one
  inside a word.

Pure checks: no database, nothing stored.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, Set, Tuple

from services.marketplace_bundles.schema import MODULE_PAGES_MAX
from services.module_host.errors import ManifestRefused, shown

PAGE_ID_GRAMMAR = r"[a-z][a-z0-9-]{0,31}"
PAGE_SEGMENT_GRAMMAR = r"[a-z0-9-]+"
PAGE_SEGMENTS_MAX = 4
PAGE_PATH_SEPARATOR = "/"
_PAGE_ID = re.compile(PAGE_ID_GRAMMAR)
# The Unicode categories a label must show at least one character of: letters, numbers, punctuation, symbols.
VISIBLE_CATEGORY_STARTS = ("L", "N", "P", "S")
CONTROL_CATEGORY = "Cc"
_PAGE_PATH = re.compile(
    rf"(?:{PAGE_SEGMENT_GRAMMAR}(?:{PAGE_PATH_SEPARATOR}{PAGE_SEGMENT_GRAMMAR}){{0,{PAGE_SEGMENTS_MAX - 1}}})?"
)

NO_PAGE = "{field} lists no page: a built-in part of socket {socket} lists 1 to {most} pages."
PAGES_ONLY_BUILT_IN = (
    "{field} lists pages on a part of socket {socket} and form {value}: only a built-in screens part lists pages."
)
NOT_A_PAGE_ID = (
    "{field} {value} is not a page id: a lower-case letter, then up to 31 lower-case letters, digits or hyphens."
)
NOT_A_PAGE_PATH = (
    "{field} {value} is not a page's path: empty for the module's own page, or one to four segments of lower-case "
    "letters, digits and hyphens joined by '/', with no '/' at either end."
)
EMPTY_LABEL = ("{field} of page {value} is empty or shows nothing: a page's label is 1 to 60 characters, at least "
               "one of them a letter, digit, punctuation mark or symbol.")
CONTROL_IN_LABEL = ("{field} of page {value} holds a control character: a page's label is plain text a person can "
                    "read.")
PAGE_TWICE = "{field} {value} is another page's {what} too: each page's {what} appears once in a manifest."


@dataclass(frozen=True)
class Page:
    """A page a built-in screens part lists: its id (the screen the build ships under ``<module id>/<id>``), its path
    under the module's own page, its label, and whether the module's menu section has an entry for it."""

    id: str
    path: str
    label: str
    menu: bool


def checked_pages(listed: Sequence[Mapping[str, Any]], where: str, *, takes_pages: bool, socket: str,
                  form: str) -> Tuple[Page, ...]:
    """A part's pages, each checked: 1 to 50 when the part ``takes_pages`` (a built-in screens part), none on any
    other part. ``where`` names the part. Raises ``ManifestRefused`` naming the field and the name."""
    field = f"{where}.pages"
    if takes_pages and not listed:
        raise ManifestRefused("part", NO_PAGE.format(field=field, socket=shown(socket), most=MODULE_PAGES_MAX))
    if listed and not takes_pages:
        raise ManifestRefused("part", PAGES_ONLY_BUILT_IN.format(field=field, socket=shown(socket), value=shown(form)))
    return tuple(_checked_page(page, f"{field}[{index}]") for index, page in enumerate(listed))


def _checked_page(page: Mapping[str, Any], where: str) -> Page:
    """One page: its id's grammar, its path's grammar, a label that shows something and holds no control
    character."""
    page_id, path, label = page["id"], page["path"], page["label"]
    if _PAGE_ID.fullmatch(page_id) is None:
        raise ManifestRefused("part", NOT_A_PAGE_ID.format(field=f"{where}.id", value=shown(page_id)))
    if _PAGE_PATH.fullmatch(path) is None:
        raise ManifestRefused("path", NOT_A_PAGE_PATH.format(field=f"{where}.path", value=shown(path)))
    if any(unicodedata.category(char) == CONTROL_CATEGORY for char in label):
        raise ManifestRefused("part", CONTROL_IN_LABEL.format(field=f"{where}.label", value=shown(page_id)))
    if not any(unicodedata.category(char).startswith(VISIBLE_CATEGORY_STARTS) for char in label):
        raise ManifestRefused("part", EMPTY_LABEL.format(field=f"{where}.label", value=shown(page_id)))
    return Page(id=page_id, path=path, label=label, menu=page["menu"])


def check_pages_once(pages_by_part: Sequence[Tuple[Page, ...]], where: str) -> None:
    """No two pages of the manifest share an id, nor a path. ``pages_by_part`` holds each part's pages in the
    manifest's order and ``where`` names the parts list. Raises ``ManifestRefused`` naming the second page's field."""
    placed = tuple((f"{where}[{part_index}].pages[{page_index}]", page)
                   for part_index, pages in enumerate(pages_by_part) for page_index, page in enumerate(pages))
    for what, code in (("id", "part"), ("path", "path")):
        twice = _first_twice((f"{at}.{what}", getattr(page, what)) for at, page in placed)
        if twice is not None:
            raise ManifestRefused(code, PAGE_TWICE.format(field=twice[0], value=shown(twice[1]), what=what))


def _first_twice(entries: Iterable[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
    """The first ``(field, value)`` whose value an earlier entry already holds, or None."""
    seen: Set[str] = set()
    for field, value in entries:
        if value in seen:
            return field, value
        seen.add(value)
    return None


__all__ = ["PAGE_ID_GRAMMAR", "PAGE_SEGMENTS_MAX", "Page", "check_pages_once", "checked_pages"]
