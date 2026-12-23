"""PRD-288 W2 (§10.4, D28) — a manifest names its built-in pages.

Pure checks, no database. Pinned:

* a built-in ``screens`` part lists its ``pages`` and reads back as ``Page`` tuples in the manifest's order:
  ``Part.pages`` on the part, ``()`` on every other part, and ``Manifest.pages`` across every part;
* the shape is the bundle format's (code 'shape', the format's own message): 50 pages at most, each exactly
  ``{id, path, label, menu}``, the caps, ``menu`` true or false;
* every meaning rule refuses with its code and a sentence naming the field and the name that broke it: a built-in
  screens part with no page, pages on a part that is not a screens part, a page of a data screens part with no
  document (§11.5: the rest of the described pages' rules are ``test_prd288_w3_pages_manifest.py``'s), the id's
  grammar, an id twice in the manifest, the path's
  grammar (empty, or one to four segments of lower-case letters, digits and hyphens, no '/' at either end), a path
  twice in the manifest, a label that is empty or shows nothing (spaces, zero-width characters), a label with a
  control character; a label in another script, with a format character inside a word, is read;
* the digest still covers the whole document, so it covers the pages, and the manifest cache serves them.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Tuple

import pytest

from services.module_host import manifest_cache
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.manifest import Page, Part, PartFile, manifest_digest, parse_manifest
from tests import helpers_prd288_w1_modules as h

MID = "acme.incidents"
OVERVIEW = h.page("overview", "", "Overview", True)
INCIDENTS = h.page("incidents", "incidents", "Incidents", True)
TEAM = h.page("team", "settings/team", "Team", False)
BUILT_IN = 1  # the built-in screens part's place in ``_document``'s parts


def _document() -> Dict[str, Any]:
    """A manifest every check passes: a records data part, then a built-in screens part with three pages."""
    return h.manifest(MID, parts=[h.data_part("records", h.RECORDS), h.built_in_part([OVERVIEW, INCIDENTS, TEAM])])


def _refusal(document: Any) -> ManifestRefused:
    with pytest.raises(ManifestRefused) as refused:
        parse_manifest(document)
    return refused.value


def _page_set(index: int, key: str, value: Any) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][BUILT_IN]["pages"][index][key] = value
    return edit


def _pages(pages: Any) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][BUILT_IN]["pages"] = copy.deepcopy(pages)
    return edit


def _part_set(index: int, key: str, value: Any) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"][index][key] = copy.deepcopy(value)
    return edit


def _no_pages(document: Dict[str, Any]) -> None:
    del document["module"]["parts"][BUILT_IN]["pages"]


def _append_part(part: Dict[str, Any]) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        document["module"]["parts"].append(copy.deepcopy(part))
    return edit


PAGE = "bundle.module.parts[1].pages"

# case name -> (edit, code, the field and the name the message must hold)
MEANING_REFUSALS: Dict[str, Tuple[Callable[[Dict[str, Any]], None], str, Tuple[str, ...]]] = {
    # a built-in screens part lists pages, and only a screens part does (a data one names each page's document)
    "a built-in screens part with no pages key": (_no_pages, "part", (PAGE, '"screens"', "lists no page")),
    "a built-in screens part with an empty list": (_pages([]), "part", (PAGE, '"screens"', "lists no page")),
    "pages on a data part": (_part_set(0, "pages", [OVERVIEW]), "part",
                             ("bundle.module.parts[0].pages", '"records"', '"data"')),
    "pages on a service part": (_append_part({**h.service_part(), "pages": [h.page("other", "other")]}), "part",
                                ("bundle.module.parts[2].pages", '"service"', '"service"')),
    "a page of a data screens part with no document": (
        _append_part({**h.data_part("screens", h.SCREENS), "pages": [h.page("x", "x")]}), "part",
        ("bundle.module.parts[2].pages[0].document", '"x"', "is missing")),
    # the id's grammar
    "an id upper-case": (_page_set(0, "id", "Overview"), "part", (f"{PAGE}[0].id", '"Overview"')),
    "an id starting with a digit": (_page_set(0, "id", "1st"), "part", (f"{PAGE}[0].id", '"1st"')),
    "an id starting with a hyphen": (_page_set(1, "id", "-incidents"), "part", (f"{PAGE}[1].id", '"-incidents"')),
    "an id with an underscore": (_page_set(2, "id", "the_team"), "part", (f"{PAGE}[2].id", '"the_team"')),
    "an id with a slash": (_page_set(2, "id", "a/b"), "part", (f"{PAGE}[2].id", '"a/b"')),
    "an empty id": (_page_set(0, "id", ""), "part", (f"{PAGE}[0].id", '""')),
    # an id once in the manifest
    "an id twice in one part": (_page_set(2, "id", "overview"), "part",
                                (f"{PAGE}[2].id", '"overview"', "another page's id")),
    "an id twice across two parts": (_append_part(h.built_in_part([h.page("overview", "more")])), "part",
                                     ("bundle.module.parts[2].pages[0].id", '"overview"', "another page's id")),
    # the path's grammar
    "a path with a leading slash": (_page_set(1, "path", "/incidents"), "path", (f"{PAGE}[1].path", '"/incidents"')),
    "a path with a trailing slash": (_page_set(1, "path", "incidents/"), "path", (f"{PAGE}[1].path", '"incidents/"')),
    "a path with an empty segment": (_page_set(2, "path", "settings//team"), "path",
                                     (f"{PAGE}[2].path", '"settings//team"')),
    "a path that is a slash": (_page_set(0, "path", "/"), "path", (f"{PAGE}[0].path", '"/"')),
    "a path of five segments": (_page_set(2, "path", "a/b/c/d/e"), "path", (f"{PAGE}[2].path", '"a/b/c/d/e"')),
    "a path upper-case": (_page_set(1, "path", "Incidents"), "path", (f"{PAGE}[1].path", '"Incidents"')),
    "a path with an underscore": (_page_set(1, "path", "open_incidents"), "path",
                                  (f"{PAGE}[1].path", '"open_incidents"')),
    "a path that climbs": (_page_set(1, "path", "../admin"), "path", (f"{PAGE}[1].path", '"../admin"')),
    "a path with a dot": (_page_set(1, "path", "incidents.json"), "path", (f"{PAGE}[1].path", '"incidents.json"')),
    "a path with a query": (_page_set(1, "path", "incidents?x=1"), "path", (f"{PAGE}[1].path", '"incidents?x=1"')),
    "a path with a space": (_page_set(1, "path", "open incidents"), "path", (f"{PAGE}[1].path", '"open incidents"')),
    # a path once in the manifest
    "the module's own page twice": (_page_set(1, "path", ""), "path", (f"{PAGE}[1].path", '""', "another page's path")),
    "a path twice across two parts": (_append_part(h.built_in_part([h.page("more", "settings/team")])), "path",
                                      ("bundle.module.parts[2].pages[0].path", '"settings/team"',
                                       "another page's path")),
    # the label
    "an empty label": (_page_set(1, "label", ""), "part", (f"{PAGE}[1].label", '"incidents"', "empty")),
    "a label of spaces": (_page_set(2, "label", "   "), "part", (f"{PAGE}[2].label", '"team"', "empty")),
    "a label of zero-width spaces": (_page_set(1, "label", "\u200b\u200b"), "part",
                                     (f"{PAGE}[1].label", '"incidents"', "shows nothing")),
    "a label with a bell": (_page_set(2, "label", "Team\x07"), "part",
                            (f"{PAGE}[2].label", '"team"', "holds a control character")),
}


@pytest.mark.parametrize("case", sorted(MEANING_REFUSALS))
def test_each_page_rule_refuses_naming_the_field_and_the_name(case):
    edit, code, named = MEANING_REFUSALS[case]
    document = _document()
    edit(document)
    refused = _refusal(document)
    assert refused.code == code and code in MANIFEST_REFUSAL_CODES, refused.message
    assert str(refused) == refused.message and refused.message.endswith(".")
    for text in named:
        assert text in refused.message, refused.message


SHAPE_REFUSALS: Dict[str, Tuple[Callable[[Dict[str, Any]], None], str]] = {
    "51 pages": (_pages([h.page(f"p{n}", f"p{n}") for n in range(51)]), f"{PAGE} has more than 50"),
    "an id over its cap": (_page_set(0, "id", "o" * 33), f"{PAGE}[0].id is longer than 32"),
    "a label over its cap": (_page_set(0, "label", "L" * 61), f"{PAGE}[0].label is longer than 60"),
    "a path over its cap": (_page_set(1, "path", "p" * 129), f"{PAGE}[1].path is longer than 128"),
    "menu that is not true or false": (_page_set(0, "menu", "yes"), f"{PAGE}[0].menu has the wrong type"),
    "an id that is no text": (_page_set(0, "id", 7), f"{PAGE}[0].id has the wrong type"),
    "a page with another key": (_page_set(0, "href", "/m/acme/incidents"), f"{PAGE}[0] has a key"),
    "a page with no menu": (_pages([{"id": "overview", "path": "", "label": "Overview"}]), f"{PAGE}[0].menu is missing"),
    "a page with no label": (_pages([{"id": "overview", "path": "", "menu": True}]), f"{PAGE}[0].label is missing"),
    "pages that are not a list": (_pages({"overview": OVERVIEW}), f"{PAGE} has the wrong type"),
}


@pytest.mark.parametrize("case", sorted(SHAPE_REFUSALS))
def test_the_pages_shape_is_the_bundle_formats(case):
    edit, message = SHAPE_REFUSALS[case]
    document = _document()
    edit(document)
    refused = _refusal(document)
    assert refused.code == "shape" and message in refused.message, refused.message


def test_pages_read_back_as_page_tuples_in_the_manifests_order():
    document = _document()
    document["module"]["parts"].append(h.built_in_part([h.page("audit", "incidents/audit/by-day/x-1", "Audit")]))

    manifest = parse_manifest(document)

    expected = (Page("overview", "", "Overview", True), Page("incidents", "incidents", "Incidents", True),
                Page("team", "settings/team", "Team", False))
    assert manifest.parts[BUILT_IN].pages == expected
    assert manifest.parts[0] == Part("records", "data", (PartFile("records.json", h.sha256(h.RECORDS["records.json"])),),
                                     None, (), (), ())
    assert manifest.parts[0].pages == ()
    assert manifest.pages == expected + (Page("audit", "incidents/audit/by-day/x-1", "Audit", True),)
    assert parse_manifest(h.manifest(h.module_id())).pages == ()


# A Persian word with a zero-width non-joiner (category Cf) inside it.
WITH_A_FORMAT_CHARACTER = "\u0646\u0645\u0627\u06cc\u200c\u06a9\u0644\u06cc"


@pytest.mark.parametrize("label", ["Open incidents", "\u6982\u8981", WITH_A_FORMAT_CHARACTER],
                         ids=["plain", "another-script", "a-format-character-inside-a-word"])
def test_a_label_that_shows_something_is_read(label):
    document = _document()
    document["module"]["parts"][BUILT_IN]["pages"][1]["label"] = label
    assert parse_manifest(document).pages[1].label == label


def test_the_widest_names_the_grammar_allows_are_read():
    longest_id = "a" + "-9" * 15 + "z"
    document = _document()
    document["module"]["parts"][BUILT_IN]["pages"] = [h.page(longest_id, "a-1/2/b-/c", "L" * 60, False)]
    (page,) = parse_manifest(document).pages
    assert (page.id, page.path, page.label, page.menu) == (longest_id, "a-1/2/b-/c", "L" * 60, False)
    assert len(longest_id) == 32


def test_the_digest_covers_the_pages_and_the_cache_serves_them():
    first = parse_manifest(_document())
    relabelled = _document()
    relabelled["module"]["parts"][BUILT_IN]["pages"][1]["label"] = "Open incidents"
    assert manifest_digest(parse_manifest(relabelled)) != manifest_digest(first)
    assert first.raw["module"]["parts"][BUILT_IN]["pages"][0]["id"] == "overview"

    manifest_cache.clear_cache()
    try:
        assert manifest_cache.parsed_manifest(MID, _document()).pages == first.pages
        assert manifest_cache.parsed_manifest(MID, relabelled).pages[1].label == "Open incidents"
    finally:
        manifest_cache.clear_cache()
