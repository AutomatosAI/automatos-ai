"""PRD-288 W3 (§11.4, §11.6, D33, D41) — a module's page document: the catalogue, its shape, its meaning, its digest,
its lock. Since PRD-300 Wave 2 (US-220) a module's page is one A2UI 1.0 ``createSurface`` message on core's
catalogue, checked by ``page_format.checked_module_page``; every case below is PRD-288's, on that form.

Pure checks, no database. Pinned:

* the catalogue in words (``describe_catalogue``) lists the ten components a module's page had, in their order,
  the six that name records marked for a module's page only, and a RecordList's properties as they were;
* every component is accepted with every property it takes (``every_component``), and §11.4's example passes whole
  against §11.1's example types; the answer is a new plain dict and the argument is left as it was;
* the shape (code 'shape'): each wrong key, cap and type is refused naming the component's id, at any depth, and
  nothing scripted gets through: a ``script`` key, an ``@call`` object in place of a text, ``onClick``, ``href``;
  HTML in a text is kept as the same characters, never read; a Button's and a tile's label show something and hold
  no control character;
* the meaning (code 'name'): every type, field, action and page named is the module's, each field of a kind its
  property takes, each where value fitting its field, and no filter, where, sort, of or timeline ``at`` on a
  sensitive field, while a sensitive field may be shown;
* the digest is the sha256 of the canonical JSON, the same whatever the key order; the lock rule's three cases.

Where A2UI's form changed a rule, the case says so: an id may hold an underscore and never a hyphen; Columns take
up to four children; a Button has one ``action``, an event (``open`` is a key it does not take; with no action it
misses one); the page's version and catalogue stand where its format was (``a2ui_pages.envelope``); the lock is the
``app_automatos_page`` extension; a where value that is null is refused by its kind (shape) before its field is
read; and a button that opens a page the module lacks is refused on ``action``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, Tuple

import pytest

from services.a2ui_pages.catalogue import CATALOG_ID, CATALOGUE, ON_MODULE, describe_catalogue
from services.a2ui_pages.document import PAGE_REFUSAL_CODES, digest_of
from services.module_host.page_meaning import evidence_types_named, locked_by
from services.module_host.records.declared import Declared
from tests import helpers_prd288_w3_pages as h
from tests import helpers_prd300_w2_module_pages as w2
from tests.helpers_prd300_w2_module_pages import Edit, drop_prop, set_create, set_event, set_prop, set_top

TEN = ("Stack", "Columns", "Heading", "Text", "Tiles", "RecordList", "Record", "RecordForm", "Timeline", "Button")
RECORD_SIX = TEN[4:]


# --------------------------------------------------------------------------- the catalogue


def test_the_catalogue_in_words_lists_the_ten_components_of_a_module_s_page():
    described = describe_catalogue()
    assert described["id"] == CATALOG_ID
    names = [entry["name"] for entry in described["components"]]
    assert [name for name in names if name in TEN] == list(TEN)
    for entry in described["components"]:
        assert [prop["name"] for prop in entry["properties"]] == list(CATALOGUE[entry["name"]].keys[2:])
        assert entry["draws"].endswith(".")
        assert all(prop["what"].endswith(".") and isinstance(prop["required"], bool) for prop in entry["properties"])
    assert [entry["name"] for entry in described["components"] if entry["on"] == ON_MODULE] == list(RECORD_SIX)
    assert all(rule.endswith(".") for rule in described["rules"])

    (record_list,) = [entry for entry in described["components"] if entry["name"] == "RecordList"]
    required = {prop["name"]: prop["required"] for prop in record_list["properties"]}
    assert required == {"type": True, "columns": True, "filters": False, "where": False, "of": False, "sort": False,
                        "open": False, "create": False}

    described["components"].clear()
    assert len(describe_catalogue()["components"]) == len(CATALOGUE)


# --------------------------------------------------------------------------- accepted


def test_every_component_with_every_property_is_accepted_and_returned_as_a_new_dict():
    document = w2.every_component()
    before = w2.copied(document)

    checked = w2.checked(document)

    assert checked.document == before and document == before
    created, given = w2.create(checked.document), w2.create(document)
    assert checked.document is not document and created["components"] is not given["components"]
    assert created["components"][0] is not given["components"][0]
    assert {item["component"] for item in created["components"]} == set(TEN)
    assert checked.locked is False


def test_the_example_of_section_11_4_passes_against_the_types_of_section_11_1():
    document = w2.example_page()
    assert w2.checked(document, h.DECLARED, where="pages/incidents.json").document == w2.example_page()


def test_html_in_a_text_is_kept_as_the_same_characters():
    html = '<script>alert(1)</script><b onclick="x()">bold</b> &amp; <a href="https://example.com">a</a>'
    document = w2.every_component()
    w2.component(document, "intro")["text"] = html
    w2.component(document, "head")["text"] = "<h1>Title</h1>"

    checked = w2.checked(document).document

    assert w2.component(checked, "intro")["text"] == html
    assert w2.component(checked, "head")["text"] == "<h1>Title</h1>"


def test_sort_by_created_at_and_a_sensitive_field_shown_are_accepted():
    document = w2.every_component()
    w2.component(document, "list")["sort"] = {"by": "created_at", "order": "desc"}
    w2.component(document, "list")["columns"] = ["name", "secret", "hidden_flag", "hidden_due"]
    w2.component(document, "one")["fields"] = ["summary", "reporter"]
    w2.component(document, "form")["fields"] = ["reporter"]
    w2.component(document, "times")["title"] = "secret"

    checked = w2.checked(document).document

    assert w2.component(checked, "list")["columns"] == ["name", "secret", "hidden_flag", "hidden_due"]
    assert w2.component(checked, "one")["fields"] == ["summary", "reporter"]


def test_page_ids_may_be_any_set():
    assert w2.checked(w2.example_page(), h.DECLARED, frozenset({"incident", "new-incident"}))


# --------------------------------------------------------------------------- the shape

LIST = 'of the component "list"'
LOCK = {"extensions": {"app_automatos_page": {"locked": "yes"}}}
SHAPE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    # nothing scripted
    "a script key on a Text": (set_prop("intro", "script", "alert(1)"), ('"intro"', '"script"', "a Text does not take")),
    "onClick on a Button": (set_prop("act", "onClick", "run()"), ('"act"', '"onClick"', "a Button does not take")),
    "an href on a RecordList": (set_prop("list", "href", "https://example.com"), ('"list"', '"href"')),
    "an @call object in place of a text": (set_prop("intro", "text", {"@call": "fetch"}),
                                           ('text of the component "intro"', "function call")),
    "a script key on the document": (set_top("script", "alert(1)"), ('"script"', "the document has the key")),
    "a script key in createSurface": (set_create("script", "alert(1)"), ('createSurface has the key "script"',)),
    "a component not in the catalogue": (set_prop("head", "component", "Html"),
                                         ('"head"', '"Html"', "not in the catalogue", "Stack, Columns")),
    "a text with a NUL": (set_prop("intro", "text", "a\x00b"), ('text of the component "intro"', "cannot carry")),
    # a key of another component, at any depth
    "children on a Heading": (set_prop("head", "children", ["intro"]), ('"head"', '"children"', "a Heading")),
    "tiles on a Text": (set_prop("intro", "tiles", []), ('"intro"', '"tiles"', "a Text")),
    "a key inside a tile": (set_prop("counts", "tiles", [{"label": "n", "type": "incident", "count": 3}]),
                            ('tiles[0] of the component "counts"', '"count"', "which it does not take")),
    "a key inside a sort": (set_prop("list", "sort", {"by": "due", "order": "asc", "then": "name"}),
                            (f"sort {LIST}", '"then"', "which it does not take")),
    "a component with no name": (drop_prop("head", "component"), ('the component "head" names no component',)),
    "a RecordList with no type": (drop_prop("list", "type"), (f"type {LIST}", "is missing")),
    "a Timeline with no at": (drop_prop("times", "at"), ('at of the component "times"', "is missing")),
    # caps
    "21 children in a Stack": (set_prop("root", "children", [f"c{n}" for n in range(21)]),
                               ('children of the component "root"', "more than 20")),
    "no child in a Stack": (set_prop("root", "children", []), ('children of the component "root"', "at least 1")),
    "one child in Columns": (set_prop("cols", "children", ["intro"]),
                             ('children of the component "cols"', "at least 2")),
    "five children in Columns": (set_prop("cols", "children", ["intro", "side", "head", "counts", "list"]),
                                 ('children of the component "cols"', "more than 4")),
    "a heading of 121 characters": (set_prop("head", "text", "H" * 121),
                                    ('text of the component "head"', "longer than 120")),
    "an empty heading": (set_prop("head", "text", ""), ('text of the component "head"', "is empty")),
    "a text of 2,001 characters": (set_prop("intro", "text", "t" * 2001),
                                   ('text of the component "intro"', "longer than 2000")),
    "no tile": (set_prop("counts", "tiles", []), ('tiles of the component "counts"', "at least 1")),
    "nine tiles": (set_prop("counts", "tiles", [{"label": "n", "type": "incident"}] * 9),
                   ('tiles of the component "counts"', "more than 8")),
    "a tile label of 61 characters": (set_prop("counts", "tiles", [{"label": "L" * 61, "type": "incident"}]),
                                      ('tiles[0].label of the component "counts"', "longer than 60")),
    "no column": (set_prop("list", "columns", []), (f"columns {LIST}", "at least 1")),
    "nine columns": (set_prop("list", "columns", ["name"] * 9), (f"columns {LIST}", "more than 8")),
    "seven filters": (set_prop("list", "filters", ["done"] * 7), (f"filters {LIST}", "more than 6")),
    "no field on a Record": (set_prop("one", "fields", []), ('fields of the component "one"', "at least 1")),
    "41 fields on a RecordForm": (set_prop("form", "fields", ["summary"] * 41),
                                  ('fields of the component "form"', "more than 40")),
    "a button label of 61 characters": (set_prop("act", "label", "B" * 61),
                                        ('label of the component "act"', "longer than 60")),
    # a label a person reads shows something and holds no control character (the manifest label's rule)
    "a button label of spaces": (set_prop("act", "label", "   "),
                                 ('label of the component "act"', "is empty or shows nothing")),
    "a button label of zero-width characters": (set_prop("act", "label", "​‍"),
                                                ('label of the component "act"', "shows nothing")),
    "a button label with a control character": (set_prop("act", "label", "Close\x07"),
                                                ('label of the component "act"', "holds a control character")),
    "a tile label of spaces": (set_prop("counts", "tiles", [{"label": "Open", "type": "incident"},
                                                            {"label": "   ", "type": "incident"}]),
                               ('tiles[1].label of the component "counts"', "is empty or shows nothing")),
    "a tile label of zero-width characters": (set_prop("counts", "tiles", [{"label": "​", "type": "incident"}]),
                                              ('tiles[0].label of the component "counts"', "shows nothing")),
    "a tile label with a control character": (set_prop("counts", "tiles", [{"label": "Open\n", "type": "incident"}]),
                                              ('tiles[0].label of the component "counts"',
                                               "holds a control character")),
    "no component": (set_create("components", []), ("components needs at least 1",)),
    "41 components": (set_create("components", [{"id": f"t{n}", "component": "Text", "text": "x"} for n in range(41)]),
                      ("components has more than 40",)),
    # types and forms
    "a document that is a list": (lambda document: None, ("a page is one A2UI message",)),
    "locked that is not true or false": (set_create("metadata", LOCK), ("app_automatos_page", '"locked": true')),
    "another version": (set_top("version", "0.9"), ('the version is "0.9"',)),
    "no version": (lambda document: document.pop("version"), ("the document has no version",)),
    "the old format's key": (set_top("format", "automatos-page/v1"), ('the document has the key "format"',)),
    "children that are not a list": (set_prop("root", "children", "head"),
                                     ('children of the component "root"', "wrong type")),
    "a sort order that is not asc or desc": (set_prop("list", "sort", {"by": "due", "order": "up"}),
                                             (f"sort.order {LIST}", "is not one of asc, desc")),
    "a sort with no by": (set_prop("list", "sort", {"order": "asc"}), (f"sort.by {LIST}", "is missing")),
    "a where value that is a list": (set_prop("list", "where", {"level": ["low", "high"]}),
                                     (f"where.level {LIST}", "wrong type")),
    "a where value that is null": (set_prop("list", "where", {"level": None}), (f"where.level {LIST}", "wrong type")),
    "a where key off the grammar": (set_prop("list", "where", {"Level": "low"}),
                                    (f"where {LIST}", 'has the name "Level"')),
    "an id upper-case": (set_prop("head", "id", "Head"), ('id of the component "Head"', "which is not")),
    "an id with a hyphen": (set_prop("head", "id", "the-head"), ('id of the component "the-head"', "no hyphen")),
    "a type upper-case": (set_prop("one", "type", "Incident"), ('type of the component "one"', "which is not")),
    "a page id with an underscore": (set_prop("list", "open", "new_incident"), (f"open {LIST}", "which is not")),
    "an id twice": (set_prop("side", "id", "intro"), ('the id "intro" is on two components',)),
    "a Button with an open beside its action": (set_prop("act", "open", "incidents"),
                                                ('"act"', '"open"', "a Button does not take")),
    "a Button with no action": (drop_prop("go", "action"), ('action of the component "go"', "is missing")),
}


@pytest.mark.parametrize("case", sorted(SHAPE_REFUSALS))
def test_each_shape_rule_refuses_naming_the_component(case):
    edit, named = SHAPE_REFUSALS[case]
    document: Any = w2.every_component()
    edit(document)
    if case == "a document that is a list":
        document = [document]
    before = copy.deepcopy(document)

    refused = w2.refused(document)

    assert refused.code == "shape" and refused.code in PAGE_REFUSAL_CODES, refused.message
    assert refused.message.startswith(f"{w2.WHERE}: ") and refused.message.endswith("."), refused.message
    assert "bundle" not in refused.message, refused.message
    assert str(refused) == refused.message
    for text in named:
        assert text in refused.message, refused.message
    assert document == before


# --------------------------------------------------------------------------- the meaning


def _tiles(*tiles: Dict[str, Any]) -> Edit:
    return set_prop("counts", "tiles", list(tiles))


MEANING_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    # types
    "a list of a type the module lacks": (set_prop("list", "type", "ticket"),
                                          (f"type {LIST}", '"ticket"', "does not declare")),
    "a tile of a type the module lacks": (_tiles({"label": "n", "type": "incident"}, {"label": "t", "type": "ticket"}),
                                          ('tiles[1].type of the component "counts"', '"ticket"')),
    "a record of a type the module lacks": (set_prop("one", "type", "ticket"),
                                            ('type of the component "one"', '"ticket"')),
    # fields
    "a column the type lacks": (set_prop("list", "columns", ["name", "nope"]),
                                (f"columns {LIST}", '"nope"', 'the type "check" does not have')),
    "a record field the type lacks": (set_prop("one", "fields", ["summary", "nope"]),
                                      ('fields of the component "one"', '"nope"')),
    "a form field the type lacks": (set_prop("form", "fields", ["nope"]), ('fields of the component "form"', '"nope"')),
    "a filter on a text field": (set_prop("list", "filters", ["name"]),
                                 (f"filters {LIST}", '"name"', "a text field", "a choice or boolean field")),
    "a filter on a number field": (set_prop("list", "filters", ["score"]),
                                   (f"filters {LIST}", '"score"', "a number field")),
    "a filter the type lacks": (set_prop("list", "filters", ["nope"]), (f"filters {LIST}", '"nope"')),
    "a sort on a boolean field": (set_prop("list", "sort", {"by": "done", "order": "asc"}),
                                  (f"sort.by {LIST}", '"done"', "a boolean field")),
    "a sort on a long_text field": (set_prop("list", "sort", {"by": "notes", "order": "asc"}),
                                    (f"sort.by {LIST}", '"notes"', "a long_text field")),
    "a sort on a field the type lacks": (set_prop("list", "sort", {"by": "nope", "order": "asc"}),
                                         (f"sort.by {LIST}", '"nope"')),
    "an of on a text field": (set_prop("list", "of", "name"), (f"of {LIST}", '"name"', "a record field")),
    "a timeline at on a text field": (set_prop("times", "at", "name"),
                                      ('at of the component "times"', '"name"', "a date or datetime")),
    "a timeline title on a long_text field": (set_prop("times", "title", "notes"),
                                              ('title of the component "times"', '"notes"')),
    "a timeline body on a number field": (set_prop("times", "body", "score"),
                                          ('body of the component "times"', '"score"')),
    "a timeline of on a date field": (set_prop("times", "of", "due"), ('of of the component "times"', '"due"')),
    # a where
    "a where on a number field": (set_prop("list", "where", {"score": 3}),
                                  (f"where {LIST}", '"score"', "a choice, boolean, record or text field")),
    "a where on a date field": (set_prop("list", "where", {"due": "2026-12-03"}), (f"where {LIST}", '"due"')),
    "a where on a field the type lacks": (set_prop("list", "where", {"nope": "x"}), (f"where {LIST}", '"nope"')),
    "a where choice not among the choices": (set_prop("list", "where", {"level": "medium"}),
                                             (f"where {LIST}", '"level"', "one of the field's choices")),
    "a where boolean given as text": (set_prop("list", "where", {"done": "true"}),
                                      (f"where {LIST}", '"done"', "true or false")),
    "a where text of 501 characters": (set_prop("list", "where", {"name": "n" * 501}), (f"where {LIST}", "up to 500")),
    "a where text given as a number": (set_prop("list", "where", {"name": 7}), (f"where {LIST}", '"name"')),
    "a where record that is no id": (set_prop("list", "where", {"incident": "not-an-id"}),
                                     (f"where {LIST}", '"incident"', "the id of a record")),
    "a tile where off its field": (_tiles({"label": "n", "type": "incident", "where": {"status": "gone"}}),
                                   ('tiles[0].where of the component "counts"', '"status"')),
    # pages and actions
    "a list opening a page the module lacks": (set_prop("list", "open", "elsewhere"),
                                               (f"open {LIST}", '"elsewhere"', "the module does not have")),
    "a list creating on a page the module lacks": (set_prop("list", "create", "elsewhere"),
                                                   (f"create {LIST}", '"elsewhere"')),
    "a form then on a page the module lacks": (set_prop("form", "then", "elsewhere"),
                                               ('then of the component "form"',)),
    "a button opening a page the module lacks": (set_event("go", "open_page", page="elsewhere"),
                                                 ('action of the component "go"', '"elsewhere"')),
    "a button running an action the module lacks": (set_event("act", "record_action", action="reopen"),
                                                    ('"act"', '"reopen"', "does not declare")),
}

SENSITIVE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    "a filter on a sensitive field": (set_prop("list", "filters", ["done", "hidden_flag"]),
                                      (f"filters {LIST}", '"hidden_flag"')),
    "a list where on a sensitive field": (set_prop("list", "where", {"secret": "x"}), (f"where {LIST}", '"secret"')),
    "a tile where on a sensitive field": (_tiles({"label": "n", "type": "check", "where": {"hidden_flag": True}}),
                                          ('tiles[0].where of the component "counts"', '"hidden_flag"')),
    "a sort on a sensitive field": (set_prop("list", "sort", {"by": "hidden_due", "order": "desc"}),
                                    (f"sort.by {LIST}", '"hidden_due"')),
    "a list of on a sensitive field": (set_prop("list", "of", "hidden_incident"), (f"of {LIST}", '"hidden_incident"')),
    "a timeline of on a sensitive field": (set_prop("times", "of", "hidden_incident"),
                                           ('of of the component "times"', '"hidden_incident"')),
    "a timeline at on a sensitive field": (set_prop("times", "at", "hidden_due"),
                                           ('at of the component "times"', '"hidden_due"')),
}


@pytest.mark.parametrize("case", sorted(MEANING_REFUSALS))
def test_each_meaning_rule_refuses_naming_the_component_and_the_name(case):
    edit, named = MEANING_REFUSALS[case]
    document = w2.every_component()
    edit(document)

    refused = w2.refused(document)

    assert refused.code == "name", refused.message
    assert refused.message.startswith(f"{w2.WHERE}: ") and refused.message.endswith("."), refused.message
    for text in named:
        assert text in refused.message, refused.message


@pytest.mark.parametrize("case", sorted(SENSITIVE_REFUSALS))
def test_a_page_never_filters_or_sorts_on_a_sensitive_field(case):
    edit, named = SENSITIVE_REFUSALS[case]
    document = w2.every_component()
    edit(document)

    refused = w2.refused(document)

    assert refused.code == "name" and "which is sensitive" in refused.message, refused.message
    for text in named:
        assert text in refused.message, refused.message


def test_the_example_against_a_module_without_its_pages_or_types_is_refused():
    assert w2.refused(w2.example_page(), declared=Declared(types=(), actions=())).code == "name"
    refused = w2.refused(w2.example_page(), h.DECLARED, frozenset({"incident"}), where="pages/incidents.json")
    assert refused.code == "name"
    assert refused.message.startswith("pages/incidents.json: create of the component \"open\"")


# --------------------------------------------------------------------------- the digest and the lock


def _reversed(value: Any) -> Any:
    """``value`` with every object's keys in the reverse order."""
    if isinstance(value, dict):
        return {key: _reversed(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed(item) for item in value]
    return value


def test_the_digest_is_the_sha256_of_the_canonical_json_whatever_the_key_order():
    document = w2.every_component()
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    digest = digest_of(document)

    assert digest == hashlib.sha256(canonical).hexdigest() and len(digest) == 64
    assert list(_reversed(document)) != list(document)
    assert digest_of(_reversed(document)) == digest
    changed = w2.every_component()
    w2.component(changed, "head")["text"] = "Open incidents"
    assert digest_of(changed) != digest


def _tile_only() -> Dict[str, Any]:
    return w2.page_of([
        {"id": "root", "component": "Stack", "children": ["counts"]},
        {"id": "counts", "component": "Tiles", "tiles": [{"label": "All", "type": "incident"}]}])


def test_the_lock_rule():
    example = w2.example_page()
    # says nothing: locked exactly when it shows an evidence type, through a component or a tile
    assert locked_by(example, h.DECLARED) is False
    assert locked_by(example, h.EVIDENCE) is True
    assert locked_by(_tile_only(), h.EVIDENCE) is True
    assert locked_by(_tile_only(), h.DECLARED) is False
    # says true: locked whatever it shows
    assert locked_by(w2.locked_page(example, True), h.DECLARED) is True
    # says false: unlocked even showing an evidence type
    assert locked_by(w2.locked_page(example, False), h.EVIDENCE) is False
    # the evidence types a document shows, each once
    assert evidence_types_named(example, h.EVIDENCE) == ("incident",)
    assert evidence_types_named(example, h.DECLARED) == ()
