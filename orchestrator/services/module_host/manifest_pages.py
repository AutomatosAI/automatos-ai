"""PRD-288 §10.4 (D28) and §11.5 (D40) — the pages a screens part lists, read for their meaning.

A ``screens`` part lists its ``pages``; no other part lists any. Each page is ``{id, path, label, menu}``, and a
page of a data screens part also names its ``document``. Two kinds of page:

* **built-in** (a ``built-in`` screens part, §10.4): 1 to 50 pages, none naming a document; the build ships each
  page's screen under ``<module id>/<page id>``;
* **described** (a ``data`` screens part, §11.5): each page names a ``document``, the path of one of THAT part's
  files, and every file of the part is the document of exactly one of its pages. A data screens part that lists
  no page at all is read as Wave 1 read it: its files are stored and name no page.

The bundle format checks their shape (``marketplace_bundles.schema.MODULE_PAGE_SPEC``: the keys, the caps,
``menu`` true or false); this module checks their meaning and refuses the first problem with a sentence that names
the field and the name that broke the rule, as ``manifest.py`` does for the rest of a manifest:

* the id is a lower-case letter, then up to 31 lower-case letters, digits or hyphens, and is once in the manifest
  across both kinds;
* the path is the page's place under the module's own page ``/m/<namespace>/<slug>``: empty for that page itself, or
  one to four segments of lower-case letters, digits and hyphens joined by ``/``, with no leading or trailing
  ``/``; and it is once in the manifest across both kinds;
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

# The two kinds of page a screens part lists (module docstring); ``None`` for a part that lists none.
KIND_BUILT_IN = "built-in"
KIND_DESCRIBED = "described"

NO_PAGE = "{field} lists no page: a built-in part of socket {socket} lists 1 to {most} pages."
PAGES_ONLY_SCREENS = (
    "{field} lists pages on a part of socket {socket} and form {value}: only a screens part lists pages, a built-in "
    "one or a data one."
)
BUILT_IN_NAMES_DOCUMENT = (
    "{field} of page {value} names a document on a built-in screens part: the build ships a built-in page, so it "
    "names no document."
)
NEEDS_DOCUMENT = (
    "{field} of page {value} is missing: each page of a data screens part names its document, the path of one of the "
    "part's files."
)
NOT_THE_PARTS_FILE = (
    "{field} of page {value} is {path}, which is not one of this part's files: a page's document is a file its own "
    "part lists."
)
DOCUMENT_TWICE = (
    "{field} of page {value} is {path}, another page's document too: each file of the part is the document of "
    "exactly one page."
)
FILE_NO_PAGE = (
    "{field} {path} is the document of no page: each file of a data screens part that lists pages is the document of "
    "exactly one of them."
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
    """A page a screens part lists: its id (on a built-in part, the screen the build ships under
    ``<module id>/<id>``), its path under the module's own page, its label, whether the module's menu section has an
    entry for it, and ``document``: on a described page, the path of the part's file that is its document; None on
    a built-in page."""

    id: str
    path: str
    label: str
    menu: bool
    document: Optional[str] = None


def checked_pages(listed: Sequence[Mapping[str, Any]], where: str, *, kind: Optional[str], socket: str, form: str,
                  files: Tuple[str, ...] = ()) -> Tuple[Page, ...]:
    """A part's pages, each checked. ``kind`` is ``KIND_BUILT_IN`` for a built-in screens part (1 to 50 pages, none
    naming a document), ``KIND_DESCRIBED`` for a data screens part (each page names one of ``files``, the part's
    file paths, and each file is the document of exactly one page), and None for any other part (no page).
    ``where`` names the part. Raises ``ManifestRefused`` naming the field and the name."""
    field = f"{where}.pages"
    if kind == KIND_BUILT_IN and not listed:
        raise ManifestRefused("part", NO_PAGE.format(field=field, socket=shown(socket), most=MODULE_PAGES_MAX))
    if listed and kind is None:
        raise ManifestRefused("part", PAGES_ONLY_SCREENS.format(field=field, socket=shown(socket), value=shown(form)))
    pages = tuple(_checked_page(page, f"{field}[{index}]") for index, page in enumerate(listed))
    if kind == KIND_BUILT_IN:
        _check_no_document(pages, field)
    if kind == KIND_DESCRIBED and pages:
        _check_documents(pages, field, files, f"{where}.files")
    return pages


def _check_no_document(pages: Tuple[Page, ...], field: str) -> None:
    """No page of a built-in screens part names a document."""
    for index, page in enumerate(pages):
        if page.document is not None:
            raise ManifestRefused("part", BUILT_IN_NAMES_DOCUMENT.format(
                field=f"{field}[{index}].document", value=shown(page.id)))


def _check_documents(pages: Tuple[Page, ...], field: str, files: Tuple[str, ...], files_field: str) -> None:
    """Each page of a data screens part names one of the part's files, no two the same, and every file is named."""
    named: Set[str] = set()
    for index, page in enumerate(pages):
        at = f"{field}[{index}].document"
        if page.document is None:
            raise ManifestRefused("part", NEEDS_DOCUMENT.format(field=at, value=shown(page.id)))
        if page.document not in files:
            raise ManifestRefused("part", NOT_THE_PARTS_FILE.format(
                field=at, value=shown(page.id), path=shown(page.document)))
        if page.document in named:
            raise ManifestRefused("part", DOCUMENT_TWICE.format(
                field=at, value=shown(page.id), path=shown(page.document)))
        named.add(page.document)
    unnamed = next(((index, path) for index, path in enumerate(files) if path not in named), None)
    if unnamed is not None:
        raise ManifestRefused("part", FILE_NO_PAGE.format(
            field=f"{files_field}[{unnamed[0]}].path", path=shown(unnamed[1])))


def _checked_page(page: Mapping[str, Any], where: str) -> Page:
    """One page: its id's grammar, its path's grammar, a label that shows something and holds no control
    character. Its ``document`` is read as it is; ``checked_pages`` says whether the part allows one."""
    page_id, path, label = page["id"], page["path"], page["label"]
    if _PAGE_ID.fullmatch(page_id) is None:
        raise ManifestRefused("part", NOT_A_PAGE_ID.format(field=f"{where}.id", value=shown(page_id)))
    if _PAGE_PATH.fullmatch(path) is None:
        raise ManifestRefused("path", NOT_A_PAGE_PATH.format(field=f"{where}.path", value=shown(path)))
    if any(unicodedata.category(char) == CONTROL_CATEGORY for char in label):
        raise ManifestRefused("part", CONTROL_IN_LABEL.format(field=f"{where}.label", value=shown(page_id)))
    if not any(unicodedata.category(char).startswith(VISIBLE_CATEGORY_STARTS) for char in label):
        raise ManifestRefused("part", EMPTY_LABEL.format(field=f"{where}.label", value=shown(page_id)))
    return Page(id=page_id, path=path, label=label, menu=page["menu"], document=page.get("document"))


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


__all__ = [
    "KIND_BUILT_IN", "KIND_DESCRIBED", "PAGE_ID_GRAMMAR", "PAGE_SEGMENTS_MAX", "Page", "check_pages_once",
    "checked_pages",
]
