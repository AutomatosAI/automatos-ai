"""PRD-288 W3 (§11.5, D40) — described pages in the manifest, and how presence, the row and the menu treat them.

Pure, no database. Pinned:

* a data ``screens`` part lists its pages as a built-in one does, each naming its ``document``; ``Page.document`` is
  that path on a described page and None on a built-in one; a module may have both kinds, in different parts, and
  stays a module of data parts when it has only data parts;
* each rule refuses with its own sentence: a described page with no document, a document that is not one of its
  part's files (another part's, or none), one document named twice, a file of the part no page names, a built-in
  page naming a document, pages on a part that is not a screens part, an id or a path once across both kinds, and
  the shape of ``document`` (the bundle format's);
* a data screens part that lists no page is read as Wave 1 read it;
* presence asks the build only for the pages of the built-in parts: a module with both kinds is present once its
  package registered its built-in pages, and a built-in page the build lacks is still named, alone;
* the row and the menu are neutral about the part's form: a described page reaches the row with its ``href`` and
  the menu (when ``menu`` is true) exactly as a built-in one does; a left-out part's pages get no menu entry and
  are not drawn, and its row lists them with ``left_out_for``, as for a built-in part (§10.4).
"""
from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, Tuple

import pytest

from services.core_menu import document as menu_document
from services.module_host import rows, visible
from services.module_host.built_in import loader
from services.module_host.built_in.registry import REGISTRY
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.manifest import Page, parse_manifest
from services.module_host.presence import NOT_HERE, PAGES_NOT_HERE, built_in_pages, presence_of
from tests import helpers_prd288_w1_modules as h1
from tests import helpers_prd288_w3_pages as h
from tests.fixtures import throwaway_built_in_module as throwaway

MID = "acme.incidents"
DESCRIBED = 1  # the described part's place in ``_document``'s parts
PART = "bundle.module.parts[1]"
PAGE_KEYS = ["id", "path", "label", "menu", "href"]

Edit = Callable[[Dict[str, Any]], None]


def _document(mid: str = MID) -> Dict[str, Any]:
    """A records data part, then a data screens part with three described pages."""
    part, _files = h.described_part(h.INCIDENT_PAGES)
    return h1.manifest(mid, parts=[h1.data_part("records", h1.RECORDS), part])


def _refusal(document: Dict[str, Any]) -> ManifestRefused:
    with pytest.raises(ManifestRefused) as refused:
        parse_manifest(document)
    return refused.value


def _page_set(index: int, key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][DESCRIBED]["pages"][index][key] = value
    return edit


def _page_drop(index: int, key: str) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        del document["module"]["parts"][DESCRIBED]["pages"][index][key]
    return edit


def _add_file(path: str) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][DESCRIBED]["files"].append({"path": path, "sha256": h.sha256("{}")})
    return edit


def _append_part(part: Dict[str, Any]) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"].append(copy.deepcopy(part))
    return edit


def _replace_described(pages: Tuple[Tuple[str, str, str, bool, str], ...]) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][DESCRIBED] = h.described_part(pages)[0]
    return edit


def _records_pages(document: Dict[str, Any]) -> None:
    document["module"]["parts"][0]["pages"] = [{**h1.page("x", "x"), "document": "records.json"}]


REFUSALS: Dict[str, Tuple[Edit, str, Tuple[str, ...]]] = {
    "a described page with no document": (_page_drop(1, "document"), "part",
                                          (f"{PART}.pages[1].document", '"incident"', "is missing")),
    "a document that is another part's file": (_page_set(0, "document", "records.json"), "part",
                                               (f"{PART}.pages[0].document", '"records.json"',
                                                "not one of this part's files")),
    "a document that is no file": (_page_set(2, "document", "pages/missing.json"), "part",
                                   (f"{PART}.pages[2].document", '"pages/missing.json"', "not one of this part's files")),
    "one document named by two pages": (
        _replace_described((("a", "", "A", True, "pages/a.json"), ("b", "b", "B", True, "pages/a.json"))), "part",
        (f"{PART}.pages[1].document", '"b"', '"pages/a.json"', "another page's document too")),
    "a file of the part no page names": (_add_file("pages/extra.json"), "part",
                                         (f"{PART}.files[3].path", '"pages/extra.json"', "the document of no page")),
    "a built-in page that names a document": (
        _append_part(h1.built_in_part([{**h1.page("board", "board", "Board"), "document": "pages/board.json"}])), "part",
        ("bundle.module.parts[2].pages[0].document", '"board"', "names no document")),
    "pages on a records part": (_records_pages, "part",
                                ("bundle.module.parts[0].pages", '"records"', '"data"', "only a screens part")),
    "an id on both kinds": (_append_part(h1.built_in_part([h1.page("incident", "board", "Board")])), "part",
                            ("bundle.module.parts[2].pages[0].id", '"incident"', "another page's id")),
    "a path on both kinds": (_append_part(h1.built_in_part([h1.page("board", "", "Board")])), "path",
                             ("bundle.module.parts[2].pages[0].path", '""', "another page's path")),
    "a described page's id off the grammar": (_page_set(0, "id", "Incidents"), "part",
                                              (f"{PART}.pages[0].id", '"Incidents"')),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_each_described_page_rule_refuses_with_its_own_sentence(case):
    edit, code, named = REFUSALS[case]
    document = _document()
    edit(document)

    refused = _refusal(document)

    assert refused.code == code and code in MANIFEST_REFUSAL_CODES, refused.message
    assert refused.message.endswith("."), refused.message
    for text in named:
        assert text in refused.message, refused.message


@pytest.mark.parametrize("value, message", [
    ("", "document is empty"),
    ("p" * 256, "document is longer than 255"),
    (5, "document has the wrong type"),
])
def test_the_documents_shape_is_the_bundle_formats(value, message):
    document = _document()
    document["module"]["parts"][DESCRIBED]["pages"][0]["document"] = value
    refused = _refusal(document)
    assert refused.code == "shape" and message in refused.message, refused.message


def test_pages_that_name_a_document_read_back_with_their_documents():
    manifest = parse_manifest(_document())

    assert manifest.parts[DESCRIBED].pages == (
        Page("incidents", "", "Incidents", True, "pages/incidents.json"),
        Page("incident", "incident", "Incident", False, "pages/incident.json"),
        Page("new-incident", "incident/new", "New incident", False, "pages/new-incident.json"),
    )
    assert manifest.pages == manifest.parts[DESCRIBED].pages and manifest.parts[0].pages == ()
    assert manifest.data_only is True


def test_a_module_may_have_both_kinds_in_different_parts():
    document = _document()
    document["module"]["parts"].append(h1.built_in_part([h1.page("board", "board", "Board", True)]))

    manifest = parse_manifest(document)

    assert [page.id for page in manifest.pages] == ["incidents", "incident", "new-incident", "board"]
    assert manifest.pages[-1] == Page("board", "board", "Board", True) and manifest.pages[-1].document is None
    assert [page.document for page in manifest.pages[:3]] == [
        "pages/incidents.json", "pages/incident.json", "pages/new-incident.json"]
    assert manifest.data_only is False


def test_a_data_screens_part_with_no_page_is_read_as_wave_1_read_it():
    manifest = parse_manifest(h1.manifest(h1.module_id()))
    assert manifest.pages == () and [part.socket for part in manifest.parts] == ["records", "screens"]


# --------------------------------------------------------------------------- presence

BUILT_IN = h1.built_in_part([h1.page(page_id, path, page_id.title()) for page_id, path in
                             zip(throwaway.PAGES, ("", "incidents"))])
DESCRIBED_PAGES = (("desk", "desk", "Desk", True, "pages/desk.json"),
                   ("ticket", "desk/ticket", "Ticket", False, "pages/ticket.json"))


def _both_kinds():
    described, _files = h.described_part(DESCRIBED_PAGES)
    return parse_manifest(h1.manifest(throwaway.MODULE_ID, parts=[h1.data_part("records", h1.RECORDS), BUILT_IN,
                                                                    described]))


@pytest.fixture
def empty_registry():
    previous = REGISTRY.reset_for_tests()
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


def _stored() -> SimpleNamespace:
    return SimpleNamespace(all_files_stored=True, services_confirmed=False)


def test_a_module_with_both_kinds_is_present_once_its_built_in_pages_are_registered(empty_registry):
    manifest = _both_kinds()
    assert [page.id for page in built_in_pages(manifest)] == list(throwaway.PAGES)

    loader.load_built_in_modules(["tests.fixtures.throwaway_built_in_module"])

    presence = presence_of(_stored(), manifest)
    assert presence.value is True and presence.reason is None


def test_a_built_in_page_the_build_lacks_is_named_and_no_described_page_is(empty_registry):
    REGISTRY.open_module(throwaway.MODULE_ID, "tests.one_page")
    REGISTRY.add_page(throwaway.MODULE_ID, "overview")

    presence = presence_of(_stored(), _both_kinds())

    assert presence.value is False
    assert presence.reason == NOT_HERE.format(missing=PAGES_NOT_HERE.format(pages="incidents"))


def test_a_module_of_data_parts_with_pages_that_name_a_document_is_present_when_its_files_are(empty_registry):
    manifest = parse_manifest(_document())
    assert built_in_pages(manifest) == ()
    assert presence_of(_stored(), manifest).value is True
    assert presence_of(SimpleNamespace(all_files_stored=False, services_confirmed=False), manifest).value is False


# --------------------------------------------------------------------------- the row and the menu


def _state(manifest, left_out=()):
    return SimpleNamespace(manifest=manifest, package=SimpleNamespace(version="0.1.0"), read_only=False,
                           left_out=tuple(left_out))


def _as_built_in(page: Page) -> Page:
    return Page(page.id, page.path, page.label, page.menu)


def test_a_described_page_reaches_the_row_and_the_menu_as_a_built_in_one_does():
    manifest = parse_manifest(_document())
    own = f"/m/acme/{manifest.slug}"
    described = manifest.parts[DESCRIBED]

    listed = rows.part_pages(manifest.id, described)

    assert listed == [
        {"id": "incidents", "path": "", "label": "Incidents", "menu": True, "href": own},
        {"id": "incident", "path": "incident", "label": "Incident", "menu": False, "href": f"{own}/incident"},
        {"id": "new-incident", "path": "incident/new", "label": "New incident", "menu": False,
         "href": f"{own}/incident/new"},
    ]
    assert all(list(page) == PAGE_KEYS for page in listed)

    module = visible.visible_module(_state(manifest))
    assert module.pages == described.pages
    entries = menu_document.module_entries(module)
    built_in = replace(module, pages=tuple(_as_built_in(page) for page in module.pages))
    assert entries == menu_document.module_entries(built_in)
    assert [entry["id"] for entry in entries] == [f"{manifest.id}/incidents"]
    assert entries[0]["href"] == own and entries[0]["match"] == [own]


def test_a_left_out_data_parts_pages_get_no_menu_entry_as_a_built_in_parts_do():
    optional = h1.module_id()
    waiting, _files = h.described_part((("later", "later", "Later", True, "pages/later.json"),))
    waiting["needs"] = [optional]
    raw = h1.manifest(h1.module_id(), optional=[optional],
                      parts=[h1.data_part("records", h1.RECORDS), h.described_part(h.INCIDENT_PAGES)[0], waiting])
    manifest = parse_manifest(raw)
    left_out = [(manifest.parts[2], optional)]

    module = visible.visible_module(_state(manifest, left_out=left_out))

    assert [page.id for page in module.pages] == ["incidents", "incident", "new-incident"]
    assert [entry["id"] for entry in menu_document.module_entries(module)] == [f"{manifest.id}/incidents"]
    parts = rows._parts(_state(manifest, left_out=left_out))
    assert [part["left_out_for"] for part in parts] == [None, None, optional]
    assert [page["id"] for page in parts[2]["pages"]] == ["later"]
