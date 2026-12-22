"""PRD-288 W3 (§11.5, §11.6, D40, D41) — each described page's default document, read from the package.

No database. Pinned:

* ``default_pages`` reads each described page's file as JSON, checks it against the module's declared types and
  actions and the ids of ALL its pages (a built-in page's id is a page ``open`` may name), and gives, by page id,
  the page, the document, its digest and whether it is locked; a built-in page has no default; ``{}`` for a module
  with no described page;
* every problem is ``ManifestRefused('page')`` with a sentence naming the file: a file the package lacks, a file that
  is not JSON, one that is JSON but not an object, and each refusal of the page check;
* ``default_pages_for`` reads a stored package once per stored manifest (``declared_of`` and the deferred files are
  read once), gives each caller its own copy, gives ``{}`` until every file is stored, reads no file for a module
  with no described page, reads again when the manifest changes, and keeps nothing it refused. The cache is cleared
  around every test.

Since PRD-300 Wave 2 the package ships its pages as A2UI messages, and a default is the checked A2UI message with
core's surface id for the page; its digest is the digest of the file as shipped. A package in the old format is
tested in ``test_prd300_w2_module_pages_v1_packages.py``.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping

import pytest

from services.a2ui_pages.document import digest_of
from services.module_host import manifest_cache, page_defaults
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import Page, parse_manifest
from services.module_host.page_defaults import DefaultPage, default_pages, default_pages_for
from services.module_host.page_format import module_surface_id, served
from tests import helpers_prd288_w1_modules as h1
from tests import helpers_prd288_w3_pages as h
from tests import helpers_prd300_w2_module_pages as w2

MID = "acme.incidents"
INCIDENT_V1 = {"format": "automatos-page/v1", "components": [
    {"id": "root", "component": "Stack", "children": ["one", "close", "back"]},
    {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "severity", "status"]},
    {"id": "close", "component": "Button", "label": "Close", "action": "close"},
    {"id": "back", "component": "Button", "label": "Board", "open": "board"},
]}
NEW_V1 = {"format": "automatos-page/v1", "locked": True, "components": [
    {"id": "root", "component": "RecordForm", "type": "incident", "fields": ["summary", "severity", "status"],
     "then": "incident"},
]}
EXAMPLE, INCIDENT_PAGE, NEW_PAGE = w2.example_page(), w2.a2ui(INCIDENT_V1), w2.a2ui(NEW_V1)
TEXTS = {"pages/incidents.json": json.dumps(EXAMPLE), "pages/incident.json": json.dumps(INCIDENT_PAGE),
         "pages/new-incident.json": json.dumps(NEW_PAGE)}
BOARD = h1.built_in_part([h1.page("board", "board", "Board")])


def _raw(mid: str = MID, texts: Mapping[str, str] = TEXTS) -> Dict[str, Any]:
    """A records data part, a data screens part with three described pages, and a built-in part with one page."""
    part, _files = h.described_part(h.INCIDENT_PAGES, texts)
    return h1.manifest(mid, parts=[h1.data_part("records", h1.RECORDS), part, BOARD])


def _files(texts: Mapping[str, str] = TEXTS) -> Dict[str, str]:
    return {**h1.RECORDS, **texts}


@pytest.fixture(autouse=True)
def fresh_caches():
    page_defaults.clear_cache()
    manifest_cache.clear_cache()
    yield
    page_defaults.clear_cache()
    manifest_cache.clear_cache()


# --------------------------------------------------------------------------- default_pages


def test_each_described_page_gets_its_checked_default():
    manifest = parse_manifest(_raw())

    defaults = default_pages(manifest, _files(), h.DECLARED)

    assert list(defaults) == ["incidents", "incident", "new-incident"]
    incidents = defaults["incidents"]
    assert isinstance(incidents, DefaultPage)
    assert incidents.page == Page("incidents", "", "Incidents", True, "pages/incidents.json")
    assert incidents.document == served(EXAMPLE, module_surface_id(MID, "incidents"))
    assert incidents.digest == digest_of(EXAMPLE) and len(incidents.digest) == 64
    assert defaults["incident"].document == served(INCIDENT_PAGE, module_surface_id(MID, "incident"))
    assert [defaults[page_id].locked for page_id in defaults] == [False, False, True]


def test_a_page_that_shows_an_evidence_type_is_locked_by_default():
    defaults = default_pages(parse_manifest(_raw()), _files(), h.EVIDENCE)
    assert [entry.locked for entry in defaults.values()] == [True, True, True]


def test_a_module_with_no_described_page_has_none():
    assert default_pages(parse_manifest(h1.manifest(h1.module_id())), h1.ALL_TEXTS, h.DECLARED) == {}


def _refused(texts: Mapping[str, str], declared=h.DECLARED) -> ManifestRefused:
    with pytest.raises(ManifestRefused) as refused:
        default_pages(parse_manifest(_raw()), _files(texts), declared)
    return refused.value


@pytest.mark.parametrize("case, texts, named", [
    ("a file that is not JSON", {**TEXTS, "pages/incident.json": "{not json"},
     ('The page document "pages/incident.json" is not JSON',)),
    ("a file that is JSON but no object", {**TEXTS, "pages/incident.json": "[]"},
     ('The page document "pages/incident.json" is JSON but not an object',)),
    ("a file the package lacks", {key: text for key, text in TEXTS.items() if key != "pages/new-incident.json"},
     ('The page document "pages/new-incident.json" is not among the package\'s files',)),
    ("a component off the catalogue", {**TEXTS, "pages/incident.json": json.dumps(w2.page_of(
        [*w2.create(INCIDENT_PAGE)["components"][:3], {"id": "back", "component": "Html", "text": "<b>x</b>"}]))},
     ('The page document "pages/incident.json": the component "back"', '"Html"')),
    ("a page the module lacks", {**TEXTS, "pages/new-incident.json": json.dumps(w2.page_of(
        [{**w2.create(NEW_PAGE)["components"][0], "then": "elsewhere"}]))},
     ('The page document "pages/new-incident.json": then of the component "root"', '"elsewhere"')),
    ("a tree with a stray component", {**TEXTS, "pages/incidents.json": json.dumps(w2.page_of(
        [*w2.create(EXAMPLE)["components"], {"id": "stray", "component": "Text", "text": "x"}]))},
     ('The page document "pages/incidents.json": the component "stray"',)),
])
def test_each_problem_is_refused_naming_the_file(case, texts, named):
    refused = _refused(texts)
    assert refused.code == "page", (case, refused.message)
    assert refused.message.endswith("."), refused.message
    for text in named:
        assert text in refused.message, refused.message


def test_a_type_the_module_does_not_declare_is_refused():
    refused = _refused(TEXTS, declared=h.Declared(types=(h.NOTE,), actions=(h.CLOSE,)))
    assert refused.code == "page" and '"incident"' in refused.message and "does not declare" in refused.message


# --------------------------------------------------------------------------- default_pages_for


class _Package:
    """A stored package: its manifest, its files (counting each read of the deferred column) and its flag."""

    def __init__(self, raw: Dict[str, Any], files: Dict[str, str], stored: bool = True) -> None:
        self.module_id = raw["module"]["id"]
        self.manifest = raw
        self.all_files_stored = stored
        self._files = files
        self.reads = 0

    @property
    def files(self) -> Dict[str, str]:
        self.reads += 1
        return self._files


@pytest.fixture
def declared_reads(monkeypatch):
    """``declared_of`` answers §11.1's example types and counts its calls."""
    calls = []

    def declared_of(manifest, files):
        calls.append(sorted(files))
        return h.DECLARED

    monkeypatch.setattr(page_defaults, "declared_of", declared_of)
    return calls


def test_a_stored_package_is_read_once_per_stored_manifest(declared_reads):
    package = _Package(_raw(), _files())

    first = default_pages_for(package)
    second = default_pages_for(package)

    assert list(first) == ["incidents", "incident", "new-incident"] and first == second
    assert package.reads == 1 and len(declared_reads) == 1
    assert declared_reads[0] == sorted(_files())


def test_each_caller_gets_its_own_copy_of_each_document(declared_reads):
    package = _Package(_raw(), _files())
    first = default_pages_for(package)
    first["incidents"].document["createSurface"]["components"].clear()
    first["incidents"].document["createSurface"]["metadata"] = {"extensions": {"app_automatos_page": {"locked": True}}}

    again = default_pages_for(package)

    assert again["incidents"].document == served(EXAMPLE, module_surface_id(MID, "incidents"))
    assert first["incidents"].document is not again["incidents"].document


def test_nothing_until_every_file_is_stored(declared_reads):
    assert default_pages_for(_Package(_raw(), {}, stored=False)) == {}
    assert declared_reads == []


def test_a_module_with_no_described_page_reads_no_file(declared_reads):
    package = _Package(h1.manifest(h1.module_id()), dict(h1.ALL_TEXTS))
    assert default_pages_for(package) == {} and package.reads == 0 and declared_reads == []


def test_a_changed_manifest_is_read_again(declared_reads):
    raw = _raw()
    package = _Package(raw, _files())
    default_pages_for(package)

    relabelled = _raw(mid=raw["module"]["id"])
    relabelled["module"]["parts"][1]["pages"][0]["label"] = "Open incidents"
    package.manifest = relabelled

    assert default_pages_for(package)["incidents"].page.label == "Open incidents"
    assert package.reads == 2 and len(declared_reads) == 2


def test_a_stored_package_that_no_longer_reads_is_refused_and_not_kept(declared_reads):
    texts = {**TEXTS, "pages/incident.json": "{not json"}
    package = _Package(_raw(texts=texts), _files(texts))

    for _ in range(2):
        with pytest.raises(ManifestRefused) as refused:
            default_pages_for(package)
        assert refused.value.code == "page"

    assert package.reads == 2 and len(declared_reads) == 2
